"""Tests for reports/pair_baselines.py, which pairs our scored pipeline rows with
Xiaoyi's baselines on the same backbone, question by question.

The synthetic tests use a tiny label set and the real pinned scorer. The real-data
tests read the baseline tree (BASELINE_TREE) and skip where it is unset or unreadable.
"""

import csv
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "reports"))

import compare_runs  # noqa: E402
import pair_baselines as pb  # noqa: E402

rpb = pb.rpb
needs_her_tree = pytest.mark.skipif(
    rpb.XIAOYI is None or not rpb.XIAOYI.is_dir(),
    reason="the baseline tree is unreadable (BASELINE_TREE)",
)


def needs_records(*paths):
    """Skip unless every path exists: the run records under runs/ are downloaded from
    the Hugging Face dataset, not kept in git. Put it next to the test, so its reason
    is the one shown when other skips also apply."""
    return pytest.mark.skipif(
        not all(p.exists() for p in paths),
        reason="run records not downloaded: see backbones/README.md",
    )


# The EXAONE-7.8B run in runs/ names the tree whose vLLM served it
# (<tree>/.backbone-venv/bin/vllm): its rows pair as served on wolf only when
# BASELINE_TREE is that tree. Without the records, needs_records skips first.
EXAONE_MANIFEST = BASE / "runs/pipeline-exaone_8b/run_manifest.json"
needs_the_exaone_runs_tree = pytest.mark.skipif(
    EXAONE_MANIFEST.exists()
    and Path(
        json.loads(EXAONE_MANIFEST.read_text())["protocol"]["runtime"]["vllm_binary"]
    ).parents[2]
    != rpb.XIAOYI,
    reason="BASELINE_TREE is not the tree the EXAONE-7.8B run in runs/ names",
)
QWEN25_MANIFEST = BASE / "runs/pipeline-qwen25_7b/run_manifest.json"
TEAMMATE = BASE / "analysis/qwen25_7b-teammate_20261115/per_question.csv"
DATASETS = ("ConflictBank-500", "RAMDocs", "RGB")
ENGINE = pb.BASELINES[:-1]  # the 7 methods her engine runs; TruthfulRAG is last
RIGHT, WRONG = ["Paris"], ["Lyon"]
LABELS = {
    qid: dict(dataset=dataset, groups=[["Paris"]], wrong_groups=[["Lyon"]])
    for qid, dataset in [
        ("cb-0000", "ConflictBank-500"),
        ("cb-0001", "ConflictBank-500"),
    ]
    + [(f"rgb-{i:04d}", "RGB") for i in range(8)]
}
HASHES = {q: f"digest-{q}" for q in LABELS}  # stand-ins for our pinned inputs' digests
# Her protocol.json and engine launch record, as far as the tool reads them
HER_PROTOCOL = dict(
    runtime="vLLM0.17.1",
    models={
        key: dict(revision="abc") for key in ("qwen3_32b", "qwen25_7b", "exaone_8b")
    },
)
LAUNCH = ["/opt/vllm", "serve", "/models/m", "--max-num-seqs", "8"]
LAUNCH_EXAONE = ["/opt/vllm", "serve", "/models/e", "--max-num-seqs", "4"]
HEADER = (
    "| Baseline | Dataset | n | Ours answer match | Baseline answer match"
    " | Baseline only | Ours only | McNemar p |"
)


@pytest.fixture(scope="module")
def scorer():
    return pb.scorer()


@pytest.fixture(scope="module")
def run(scorer):
    return scorer[0]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(qid, method, answers, status="answered", **extra):
    return dict(
        question_id=qid, method=method, status=status, accepted_answers=answers, **extra
    )


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def our_csv_rows(right, key="qwen3_32b", methods=pb.OURS):
    """Our scored rows as the runner writes them: answer match 1 for `right`."""
    rows = []
    for method in methods:
        for qid, label in LABELS.items():
            v = int(qid in right)
            rows.append(
                dict(
                    model=key,
                    question_id=qid,
                    dataset=label["dataset"],
                    method=method,
                    answer_match=v,
                    strict_set=v,
                    labeled_wrong=1 - v,
                    failed=0,
                    abstained=0,
                )
            )
    return rows


# ---- The pins and the scorer's origin ----


@pytest.mark.parametrize("path", list(rpb.SCORE_PINS), ids=lambda path: path.name)
def test_scorer_refuses_a_changed_pin(path, monkeypatch):
    monkeypatch.setitem(rpb.SCORE_PINS, path, "0" * 64)
    with pytest.raises(rpb.Refuse, match="pinned files changed"):
        pb.scorer()


def test_scorer_must_come_from_core(monkeypatch, tmp_path):
    monkeypatch.setattr(rpb, "CORE", tmp_path)
    with pytest.raises(rpb.Refuse, match="scorer must come from"):
        pb.scorer()


def test_input_hashes_refuse_a_changed_pin(monkeypatch):
    monkeypatch.setitem(rpb.RUN_PINS, rpb.INPUTS, "0" * 64)
    with pytest.raises(rpb.Refuse, match="pinned files changed"):
        pb.input_hashes()


# ---- Pairing ----


def test_pair_direction_and_exact_p(tmp_path, run):
    base_right = {"rgb-0000", "rgb-0006", "cb-0000"}
    ours_right = {f"rgb-{i:04d}" for i in range(1, 7)}
    records = [
        record(q, "plain_1024", RIGHT if q in base_right else WRONG) for q in LABELS
    ]
    records[1] = record("cb-0001", "plain_1024", [], status="parse_error")
    scored = pb.rescore({"plain_1024": records}, run.score, LABELS)
    write_csv(tmp_path / "per_question.csv", our_csv_rows(ours_right))
    ours = pb.our_rows(tmp_path / "per_question.csv", "qwen3_32b", LABELS)
    cells = pb.pair(ours, scored, LABELS, run.NAMES)
    assert [(c["ours"], c["baseline"], c["dataset"]) for c in cells] == [
        (method, "plain_1024", dataset)
        for method in pb.OURS
        for dataset in ("ConflictBank-500", "RGB")
    ]
    by = {(c["ours"], c["dataset"]): c for c in cells}
    rgb = by["evidence_map", "RGB"]
    assert (rgb["n"], rgb["baseline_answer_match"], rgb["ours_answer_match"]) == (
        8,
        2,
        6,
    )
    # baseline_only is b (the baseline right, ours wrong); ours_only is c
    assert (rgb["baseline_only"], rgb["ours_only"]) == (1, 5)
    assert rgb["mcnemar_p"] == compare_runs.mcnemar(1, 5) == 0.21875
    for c in cells:
        assert (
            c["baseline_answer_match"] - c["ours_answer_match"]
            == c["baseline_only"] - c["ours_only"]
        )
    cb = by["evidence_map_memory", "ConflictBank-500"]
    assert (cb["n"], cb["baseline_answer_match"], cb["ours_answer_match"]) == (2, 1, 0)
    assert (cb["baseline_failed"], cb["ours_failed"], cb["mcnemar_p"]) == (1, 0, 1.0)
    assert rgb["baseline_name"] == "Plain RAG" and rgb["ours_pct"] == 75.0


# ---- Her records ----


def test_check_records_refuses_other_question_sets(run):
    good = [record(q, "madam", RIGHT, input_hash=HASHES[q]) for q in LABELS]
    assert pb.check_records(good, "madam", LABELS, HASHES) == len(LABELS)
    unhashed = [record(q, "madam", RIGHT) for q in LABELS]
    assert pb.check_records(unhashed, "madam", LABELS, HASHES) == 0
    cases = {
        "1 missing": good[1:],
        "duplicate": good + good[:1],
        "1 unknown": good + [record("rgb-0999", "madam", RIGHT)],
        "another method": [dict(good[0], method="trust")] + good[1:],
        "list of strings": [dict(good[0], accepted_answers="Paris")] + good[1:],
        "input_hash": [dict(good[0], input_hash="digest-other")] + good[1:],
    }
    for match, records in cases.items():
        with pytest.raises(rpb.Refuse, match=match):
            pb.check_records(records, "madam", LABELS, HASHES)


def audit(tree, key, method, outputs, /, **changes):
    """Her method audit of `outputs` ({path in her tree: sha256}), with `changes` to
    its fields. Like hers, its file_hashes cover more than the outputs: here her
    protocol.json."""
    path = tree / pb.XA / "method_audits" / key / f"{method}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    receipt = dict(
        model=key,
        method=method,
        complete=True,
        network_disabled_exact_replay=True,
        questions=len(LABELS),
        file_hashes={str(pb.PROTOCOL): sha(tree / pb.PROTOCOL), **outputs},
        output_file_hashes=outputs,
    )
    path.write_text(json.dumps(dict(receipt, **changes)))
    return path


def audited_outputs(tree, method, key="qwen3_32b"):
    path = tree / pb.XA / "method_audits" / key / f"{method}.json"
    return json.loads(path.read_text())["output_file_hashes"]


def make_matrix(tree, key="qwen3_32b"):
    """A tiny copy of her external-matrix layout: protocol.json and the engine launch
    record, the 7 engine methods' records (with our inputs' digests) under their method
    audits, and her matrix CSV with TruthfulRAG not run."""
    (tree / pb.PLAN).mkdir(parents=True)
    (tree / pb.PROTOCOL).write_text(json.dumps(HER_PROTOCOL))
    launch = tree / pb.PLAN / f"{key}_engine_launch.json"
    launch.write_text(json.dumps(dict(args=LAUNCH)))
    for method in ENGINE:
        folder = tree / pb.MATRIX / key / "full/questions" / method
        folder.mkdir(parents=True)
        hashes = {}
        for qid in LABELS:
            path = folder / f"{qid}.json"
            path.write_text(
                json.dumps(record(qid, method, RIGHT, input_hash=HASHES[qid]))
            )
            hashes[str(path.relative_to(tree))] = sha(path)
        audit(tree, key, method, hashes)
    rows = [
        dict(model=key, method=m, status="Complete", verified_complete="True")
        for m in ENGINE
    ]
    rows.append(
        dict(
            model=key,
            method="truthfulrag_label_free",
            status="needs_review",
            verified_complete="False",
        )
    )
    write_csv(tree / pb.XA / "Model_Method_Matrix.csv", rows)
    return tree / pb.MATRIX / key / "full/questions"


def her_rows(scored, key="qwen3_32b"):
    """Her per-question rows of scored records, as her runner writes them."""
    return [
        dict(
            model=key,
            question_id=qid,
            dataset=LABELS[qid]["dataset"],
            method=method,
            **values,
        )
        for method, by_question in scored.items()
        for qid, values in by_question.items()
    ]


def score_matrix(tree, run, key="qwen3_32b", legs=("engine",)):
    """Her per_question_<leg>.csv for the records of each leg (make_matrix's: the
    engine's), scored as her runner (work/external_matrix.py in her course tree)
    scores them, with the scorer itself."""
    for leg in legs:
        scored = {}
        for method in pb.LEGS[leg]:
            folder = tree / pb.MATRIX / key / "full/questions" / method
            scored[method] = {}
            for path in sorted(folder.glob("*.json")):
                r = json.loads(path.read_text())
                label = LABELS[r["question_id"]]
                scored[method][r["question_id"]] = run.score(
                    r["accepted_answers"],
                    r["status"],
                    label["groups"],
                    label["wrong_groups"],
                )
        path = tree / pb.XA / key / f"per_question_{leg}.csv"
        write_csv(path, her_rows(scored, key))


def test_matrix_baselines_need_their_audits(tmp_path):
    make_matrix(tmp_path / "good")
    records, receipts, unavailable = pb.matrix_baselines(
        "qwen3_32b", LABELS, tmp_path / "good"
    )
    assert list(records) == list(ENGINE)
    assert all(len(found) == len(LABELS) for found in records.values())
    assert unavailable == {
        "truthfulrag_label_free": "no records; her status needs_review"
    }
    assert receipts["madam"]["records"] == len(LABELS)
    assert receipts["madam"]["receipt_sha256"] == sha(
        Path(receipts["madam"]["receipt"])
    )

    def refused(name, change, match):
        tree = tmp_path / name
        questions = make_matrix(tree)
        change(tree, questions)
        with pytest.raises(rpb.Refuse, match=match):
            pb.matrix_baselines("qwen3_32b", LABELS, tree)

    def edit(tree, questions):
        with (questions / "madam/rgb-0003.json").open("a") as f:
            f.write(" ")

    def protocol_changed(tree, questions):
        (tree / pb.PROTOCOL).write_text(json.dumps(dict(HER_PROTOCOL, runtime="x")))

    def protocol_deleted(tree, questions):
        (tree / pb.PROTOCOL).unlink()

    def edit_outside_file_hashes(tree, questions):
        # an audit whose file_hashes leave the outputs out still binds each of them
        outputs = audited_outputs(tree, "madam")
        protocol = {str(pb.PROTOCOL): sha(tree / pb.PROTOCOL)}
        audit(tree, "qwen3_32b", "madam", outputs, file_hashes=protocol)
        edit(tree, questions)

    def misnamed(tree, questions):
        path = questions / "trust/rgb-0001.json"
        path.write_text(json.dumps(record("rgb-0000", "trust", RIGHT)))
        hashes = audited_outputs(tree, "trust")
        hashes[str(path.relative_to(tree))] = sha(path)
        audit(tree, "qwen3_32b", "trust", hashes)

    def extra(tree, questions):
        (questions / "madam/rgb-0100.json").write_text("{}")

    def vanished(tree, questions):
        for path in (questions / "plain_1024").iterdir():
            path.unlink()
        (questions / "plain_1024").rmdir()

    refused("edited", edit, "changed or missing since her audit.*rgb-0003.json")
    refused("protocol", protocol_changed, "changed or missing.*protocol.json")
    refused("deleted", protocol_deleted, "changed or missing.*protocol.json")
    refused("outside", edit_outside_file_hashes, "rgb-0003.json changed since")
    refused("misnamed", misnamed, "file name")
    refused("extra", extra, "audited file set")
    refused("vanished", vanished, "verified complete")

    # Records without a method audit are not paired; the audited methods still are.
    tree = tmp_path / "unaudited"
    questions = make_matrix(tree)
    (tree / pb.XA / "method_audits/qwen3_32b/plain_1024.json").unlink()
    # her TruthfulRAG leg writes its records one at a time and no method audit
    (questions / "truthfulrag_label_free").mkdir()
    started = questions / "truthfulrag_label_free/cb-0000.json"
    started.write_text(json.dumps(record("cb-0000", "truthfulrag_label_free", RIGHT)))
    records, receipts, unavailable = pb.matrix_baselines("qwen3_32b", LABELS, tree)
    assert list(records) == list(ENGINE[1:]) == list(receipts)
    assert unavailable == {
        "plain_1024": "records but no method audit; her status Complete",
        "truthfulrag_label_free": "records but no method audit;"
        " her status needs_review",
    }


@pytest.mark.parametrize(
    "field, value",
    [
        ("complete", False),
        ("network_disabled_exact_replay", False),
        ("questions", len(LABELS) + 1),
        ("model", "qwen35_35b"),
        ("method", "madam"),
    ],
)
def test_matrix_baselines_refuse_an_audit_that_fails(field, value, tmp_path):
    make_matrix(tmp_path)
    outputs = audited_outputs(tmp_path, "trust")
    audit(tmp_path, "qwen3_32b", "trust", outputs, **{field: value})
    with pytest.raises(rpb.Refuse, match="trust.json is not a valid audit"):
        pb.matrix_baselines("qwen3_32b", LABELS, tmp_path)


def make_replay(tree, run, key="exaone_8b"):
    """A tiny copy of her external-matrix layout for a backbone with no method audits:
    all 8 methods' records (with our inputs' digests), each leg's launch record and
    the receipt her runner writes once it has replayed the whole leg, her
    per_question_<leg>.csv, and her matrix rows, all Complete. The engine baselines
    answer every question right but one MADAM-RAG parse error; TruthfulRAG answers
    every question wrong."""
    (tree / pb.PLAN).mkdir(parents=True, exist_ok=True)
    if not (tree / pb.PROTOCOL).exists():
        (tree / pb.PROTOCOL).write_text(json.dumps(HER_PROTOCOL))
    full = tree / pb.MATRIX / key / "full"
    for leg, methods in pb.LEGS.items():
        launch = tree / pb.PLAN / f"{key}_{leg}_launch.json"
        launch.write_text(json.dumps(dict(args=LAUNCH_EXAONE, leg=leg)))
        counts = {}
        for method in methods:
            folder = full / "questions" / method
            folder.mkdir(parents=True)
            for qid in LABELS:
                answers = WRONG if method == pb.TRUTHFUL_METHOD else RIGHT
                status = "answered"
                if (method, qid) == ("madam", "rgb-0003"):
                    answers, status = [], "parse_error"
                r = record(qid, method, answers, status, input_hash=HASHES[qid])
                (folder / f"{qid}.json").write_text(json.dumps(r))
            counts[method] = dict(n=len(LABELS), failed=int(method == "madam"))
        receipt = dict(complete=True, counts=counts, questions=len(LABELS))
        (full / f"{leg}_replay.json").write_text(json.dumps(receipt))
    path = tree / pb.XA / "Model_Method_Matrix.csv"
    rows = read_csv(path) if path.exists() else []
    rows += [
        dict(model=key, method=m, status="Complete", verified_complete="True")
        for m in pb.BASELINES
    ]
    write_csv(path, rows)
    score_matrix(tree, run, key, legs=pb.LEGS)
    return full / "questions"


def records_digest(folder):
    """The digest of a folder of records that replay_baselines keeps: the sha256 of
    the JSON of {file name: sha256 of its bytes}, keys sorted."""
    hashes = {p.name: sha(p) for p in folder.glob("*.json")}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def test_replay_baselines_need_complete_leg_receipts(tmp_path, run):
    questions = make_replay(tmp_path / "good", run)
    records, receipts, unavailable = pb.replay_baselines(
        "exaone_8b", LABELS, tmp_path / "good"
    )
    assert list(records) == list(pb.BASELINES) and unavailable == {}
    assert all(len(found) == len(LABELS) for found in records.values())
    full = questions.parent
    for method in pb.BASELINES:
        leg = "truthful" if method == pb.TRUTHFUL_METHOD else "engine"
        receipt = full / f"{leg}_replay.json"
        assert receipts[method]["receipt"] == str(receipt)
        assert receipts[method]["receipt_sha256"] == sha(receipt)
        # her receipts hash no record, so the records' own digest is kept
        assert receipts[method]["records_sha256"] == records_digest(questions / method)

    def refused(name, change, match):
        tree = tmp_path / name
        questions = make_replay(tree, run)
        change(tree, questions)
        with pytest.raises(rpb.Refuse, match=match):
            pb.replay_baselines("exaone_8b", LABELS, tree)

    def failed(tree, questions):
        r = record("cb-0001", "trust", [], "parse_error", input_hash=HASHES["cb-0001"])
        (questions / "trust/cb-0001.json").write_text(json.dumps(r))

    def gone(tree, questions):
        (questions / pb.TRUTHFUL_METHOD / "rgb-0005.json").unlink()

    def extra(tree, questions):
        r = record("rgb-0100", "plain_1024", RIGHT)
        (questions / "plain_1024/rgb-0100.json").write_text(json.dumps(r))

    def misnamed(tree, questions):
        r = record("rgb-0000", "robust_keyword", RIGHT)
        (questions / "robust_keyword/rgb-0001.json").write_text(json.dumps(r))

    def vanished(tree, questions):
        shutil.rmtree(questions / "madam")

    refused("failed", failed, "engine_replay.json counts trust as")
    refused("gone", gone, "truthful_replay.json counts truthfulrag_label_free as")
    refused("extra", extra, "engine_replay.json counts plain_1024 as")
    refused("misnamed", misnamed, "rgb-0001.json: file name is not its question_id")
    refused("vanished", vanished, "engine_replay.json counts madam as")

    # A leg without a complete replay of every question is not paired; the other leg
    # still is.
    for name, change in [
        ("absent", None),
        ("incomplete", dict(complete=False)),
        ("smoke", dict(questions=12)),
    ]:
        tree = tmp_path / name
        questions = make_replay(tree, run)
        path = questions.parent / "truthful_replay.json"
        if change is None:
            path.unlink()
        else:
            path.write_text(json.dumps(dict(json.loads(path.read_text()), **change)))
        records, receipts, unavailable = pb.replay_baselines("exaone_8b", LABELS, tree)
        assert list(records) == list(ENGINE) == list(receipts)
        assert unavailable == {
            pb.TRUTHFUL_METHOD: "no complete truthful_replay.json; her status Complete"
        }


def make_supplement(root, names):
    """A tiny supplement: the 7 engine baselines in predictions.jsonl.gz, TruthfulRAG's
    per-question folders, the 75-row table's counts, and manifest.json over them."""
    predictions = root / pb.PREDICTIONS
    predictions.parent.mkdir(parents=True)
    with gzip.open(predictions, "wt") as f:
        for method in ENGINE:
            for qid in LABELS:
                line = record(qid, method, RIGHT, source=f"runs/{method}/{qid}.json")
                f.write(json.dumps(line) + "\n")
    for qid in LABELS:
        path = root / pb.TRUTHFUL / qid / "prediction.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(record(qid, "truthfulrag_label_free", WRONG)))
    rows = []
    for method in pb.BASELINES:
        for dataset in ("ConflictBank-500", "RGB"):
            n = sum(label["dataset"] == dataset for label in LABELS.values())
            right = n if method in ENGINE else 0
            counts = [n, right, right, n - right, 0, 0]
            rows.append(
                dict(
                    model=pb.REFERENCE_MODEL,
                    metric="answer_boundary_v2",
                    dataset=dataset,
                    method=names[method],
                    **dict(zip(["n", "answer_match", "strict_set"], counts[:3])),
                    labeled_wrong=counts[3],
                    failed=0,
                    abstained=0,
                )
            )
    write_csv(root / pb.REFERENCE, rows)
    sign(root)


def sign(root):
    files = [root / pb.PREDICTIONS, root / pb.REFERENCE]
    files += sorted((root / pb.TRUTHFUL).glob("*/prediction.json"))
    manifest = {str(path.relative_to(root)): sha(path) for path in files}
    (root / "manifest.json").write_text(json.dumps(manifest))


def test_supplement_baselines_and_her_counts(tmp_path, run):
    make_supplement(tmp_path, run.NAMES)
    records, receipts, unavailable = pb.supplement_baselines(tmp_path)
    assert list(records) == list(pb.BASELINES) and unavailable == {}
    assert receipts["truthfulrag_label_free"]["records"] == len(LABELS)
    scored = pb.rescore(records, run.score, LABELS)
    pb.check_supplement_scores(scored, LABELS, run, tmp_path)

    # one count changed in the table, its manifest entry updated with it
    rows = read_csv(tmp_path / pb.REFERENCE)
    rows[0]["answer_match"] = str(int(rows[0]["answer_match"]) - 1)
    write_csv(tmp_path / pb.REFERENCE, rows)
    sign(tmp_path)
    with pytest.raises(rpb.Refuse, match="answer_match"):
        pb.check_supplement_scores(scored, LABELS, run, tmp_path)
    # the same change without the manifest
    make_supplement(tmp_path / "unsigned", run.NAMES)
    write_csv(tmp_path / "unsigned" / pb.REFERENCE, rows)
    with pytest.raises(rpb.Refuse, match="manifest"):
        pb.check_supplement_scores(scored, LABELS, run, tmp_path / "unsigned")
    # a table row of another metric version, signed
    make_supplement(tmp_path / "metric", run.NAMES)
    rows = read_csv(tmp_path / "metric" / pb.REFERENCE)
    rows[0]["metric"] = "answer_boundary_v1"
    write_csv(tmp_path / "metric" / pb.REFERENCE, rows)
    sign(tmp_path / "metric")
    with pytest.raises(rpb.Refuse, match="no row for"):
        pb.check_supplement_scores(scored, LABELS, run, tmp_path / "metric")
    # a record edited after packaging
    make_supplement(tmp_path / "edited", run.NAMES)
    path = tmp_path / "edited" / pb.TRUTHFUL / "rgb-0002/prediction.json"
    path.write_text(json.dumps(record("rgb-0002", "truthfulrag_label_free", RIGHT)))
    with pytest.raises(rpb.Refuse, match="manifest"):
        pb.supplement_baselines(tmp_path / "edited")
    # a TruthfulRAG prediction the manifest lists, gone
    make_supplement(tmp_path / "gone", run.NAMES)
    (tmp_path / "gone" / pb.TRUTHFUL / "rgb-0004/prediction.json").unlink()
    with pytest.raises(rpb.Refuse, match="manifest.json lists"):
        pb.supplement_baselines(tmp_path / "gone")
    # a record filed under another question
    make_supplement(tmp_path / "moved", run.NAMES)
    path = tmp_path / "moved" / pb.TRUTHFUL / "rgb-0002/prediction.json"
    path.write_text(json.dumps(record("rgb-0003", "truthfulrag_label_free", WRONG)))
    sign(tmp_path / "moved")
    with pytest.raises(rpb.Refuse, match="folder"):
        pb.supplement_baselines(tmp_path / "moved")


def test_check_matrix_scores_refuses_any_difference(tmp_path, run):
    records = [
        record(q, "plain_1024", RIGHT if i % 2 else WRONG) for i, q in enumerate(LABELS)
    ]
    scored = pb.rescore({"plain_1024": records}, run.score, LABELS)
    rows = her_rows(scored)
    path = tmp_path / pb.XA / "qwen3_32b/per_question_engine.csv"
    write_csv(path, rows)
    pb.check_matrix_scores(scored, "qwen3_32b", LABELS, tmp_path)

    def changed(index, **values):
        return [dict(r, **values) if i == index else r for i, r in enumerate(rows)]

    for match, bad in [
        ("differs", changed(3, answer_match=1 - rows[3]["answer_match"])),
        ("differs", changed(4, model="qwen35_35b")),
        ("differs", changed(5, dataset="RAMDocs")),
        ("does not hold exactly", rows[1:]),
        ("does not hold exactly", rows + rows[:1]),
    ]:
        write_csv(path, bad)
        with pytest.raises(rpb.Refuse, match=f"per_question_engine.csv {match}"):
            pb.check_matrix_scores(scored, "qwen3_32b", LABELS, tmp_path)


def test_check_matrix_scores_per_leg(tmp_path, run):
    """Each paired method against its own leg's file, as her runner writes them;
    the rows of a method not paired here are not compared."""
    records = {
        method: [
            record(q, method, RIGHT if i % 2 else WRONG) for i, q in enumerate(LABELS)
        ]
        for method in ("plain_1024", "madam", pb.TRUTHFUL_METHOD)
    }
    scored = pb.rescore(records, run.score, LABELS)
    paired = {m: scored[m] for m in ("plain_1024", pb.TRUTHFUL_METHOD)}
    folder = tmp_path / pb.XA / "qwen3_32b"
    engine = her_rows({m: scored[m] for m in ("plain_1024", "madam")})
    write_csv(folder / "per_question_engine.csv", engine)
    with pytest.raises(rpb.Refuse, match="per_question_truthful.csv is absent"):
        pb.check_matrix_scores(paired, "qwen3_32b", LABELS, tmp_path)
    truthful = her_rows({pb.TRUTHFUL_METHOD: scored[pb.TRUTHFUL_METHOD]})
    write_csv(folder / "per_question_truthful.csv", truthful)
    pb.check_matrix_scores(paired, "qwen3_32b", LABELS, tmp_path)
    truthful[0]["answer_match"] = 1 - truthful[0]["answer_match"]
    write_csv(folder / "per_question_truthful.csv", truthful)
    with pytest.raises(rpb.Refuse, match="per_question_truthful.csv differs"):
        pb.check_matrix_scores(paired, "qwen3_32b", LABELS, tmp_path)


# ---- Our rows ----


def test_our_rows_refusals(tmp_path):
    rows = our_csv_rows({"rgb-0001"})
    path = tmp_path / "per_question.csv"
    write_csv(path, rows)
    ours = pb.our_rows(path, "qwen3_32b", LABELS)
    assert list(ours) == list(pb.OURS)
    assert ours["evidence_map"]["rgb-0001"]["answer_match"] == 1
    assert ours["evidence_map"]["rgb-0002"]["labeled_wrong"] == 1
    write_csv(path, our_csv_rows({"rgb-0001"}, methods=["evidence_map"]))
    assert list(pb.our_rows(path, "qwen3_32b", LABELS)) == ["evidence_map"]

    def changed(index, **values):
        return [dict(r, **values) if i == index else r for i, r in enumerate(rows)]

    cases = {
        "model": changed(4, model="qwen35_35b"),
        "1 missing": rows[1:],
        "duplicate": rows + rows[-1:],
        "dataset": changed(0, dataset="RAMDocs"),
        "method": changed(0, method="plain_1024"),
        "0 or 1": changed(2, answer_match=2),
    }
    for match, bad in cases.items():
        write_csv(path, bad)
        with pytest.raises(rpb.Refuse, match=match):
            pb.our_rows(path, "qwen3_32b", LABELS)
    write_csv(path, [{k: v for k, v in r.items() if k != "abstained"} for r in rows])
    with pytest.raises(rpb.Refuse, match="header"):
        pb.our_rows(path, "qwen3_32b", LABELS)


def test_revisions(tmp_path):
    tree = tmp_path / "xiaoyi"
    (tree / pb.PROTOCOL).parent.mkdir(parents=True)
    (tree / pb.PROTOCOL).write_text(
        json.dumps({"models": {"qwen3_32b": {"revision": "abc"}}})
    )
    analysis = tmp_path / "analysis/pipeline-qwen3_32b"
    analysis.mkdir(parents=True)
    ours = analysis / "per_question.csv"
    assert pb.our_manifest(ours) is None  # no score_receipt.json
    out = tmp_path / "runs/pipeline-qwen3_32b"
    out.mkdir(parents=True)
    (analysis / "score_receipt.json").write_text(json.dumps({"out": str(out)}))
    assert pb.our_manifest(ours) is None  # a receipt but no manifest: the teammate rows
    assert pb.revisions("qwen3_32b", None, tree) == dict(
        ours=None, baselines="abc", checked=False
    )
    manifest = out / "run_manifest.json"
    manifest.write_text(json.dumps({"protocol": {"backbone": {"revision": "abc"}}}))
    assert pb.our_manifest(ours) == manifest
    assert pb.revisions("qwen3_32b", manifest, tree) == dict(
        ours="abc", baselines="abc", checked=True
    )
    manifest.write_text(json.dumps({"protocol": {"backbone": {"revision": "abd"}}}))
    with pytest.raises(rpb.Refuse, match="revision"):
        pb.revisions("qwen3_32b", manifest, tree)


@needs_records(QWEN25_MANIFEST)
def test_our_manifest_reads_a_relative_out_as_the_repos():
    # a relative out dir is the repo's, as the runner's score step records it
    beast = BASE / "analysis/pipeline-qwen25_7b/per_question.csv"
    assert pb.our_manifest(beast) == QWEN25_MANIFEST


# ---- main() ----


def test_main_reads_her_tree_where_the_setting_puts_it(tmp_path):
    # BASELINE_TREE moves the baseline tree for the pairing as for the runner: where
    # it names no tree, main() refuses with that path and writes nothing.
    absent, out = tmp_path / "nlp576", tmp_path / "out"
    env = dict(os.environ, BASELINE_TREE=str(absent))
    command = [sys.executable, str(BASE / "reports/pair_baselines.py"), "qwen3_32b"]
    found = subprocess.run(
        command + ["--out", str(out)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert found.returncode == 1
    assert f"refused: {absent} is unreadable here" in found.stderr
    assert not out.exists()


def test_main_needs_the_tree_setting(tmp_path):
    # Without BASELINE_TREE there are no baseline records to read: main() refuses,
    # naming the setting, and writes nothing.
    env = {k: v for k, v in os.environ.items() if k != "BASELINE_TREE"}
    command = [sys.executable, str(BASE / "reports/pair_baselines.py"), "qwen3_32b"]
    found = subprocess.run(
        command + ["--out", str(tmp_path / "out")],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert found.returncode == 1
    assert "refused: set BASELINE_TREE" in found.stderr
    assert not (tmp_path / "out").exists()


def test_main_refuses_before_writing(tmp_path, capsys):
    # Llama-3.3-70B ran pipeline only, with no baselines of hers
    assert pb.main(["llama33_70b_fp8", "--out", str(tmp_path / "a")]) == 1
    assert "no Xiaoyi baselines" in capsys.readouterr().err
    absent = tmp_path / "analysis/pipeline-qwen3_32b/per_question.csv"
    argv = ["qwen3_32b", "--ours", str(absent), "--out", str(tmp_path / "b")]
    assert pb.main(argv) == 1
    assert "refused:" in capsys.readouterr().err
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists()


@pytest.fixture
def trees(tmp_path, monkeypatch, scorer):
    """main() on tiny trees: her matrix (with her scored CSVs: Qwen3-32B under method
    audits, EXAONE-7.8B under replay receipts) and the supplement, all for LABELS, the
    pinned scorer's module with LABELS as the label set, and HASHES as our pinned
    inputs' digests."""
    run, _, files = scorer
    tree, supplement = tmp_path / "xiaoyi", tmp_path / "supplement"
    make_matrix(tree)
    score_matrix(tree, run)
    make_replay(tree, run)
    make_supplement(supplement, run.NAMES)
    monkeypatch.setattr(pb, "scorer", lambda: (run, LABELS, files))
    monkeypatch.setattr(pb, "input_hashes", lambda: HASHES)
    monkeypatch.setattr(rpb, "XIAOYI", tree)
    monkeypatch.setattr(rpb, "SUPPLEMENT", supplement)
    return tree, supplement


def pair_main(key, tmp_path):
    """main() on our rows of `key` (answer match 1 for rgb-0001 only), out to
    tmp_path/out."""
    ours = tmp_path / "ours/per_question.csv"
    write_csv(ours, our_csv_rows({"rgb-0001"}, key=key))
    return pb.main([key, "--ours", str(ours), "--out", str(tmp_path / "out")])


@pytest.mark.parametrize(
    "key, baselines, unavailable",
    [
        (
            "qwen3_32b",
            ENGINE,
            {"truthfulrag_label_free": "no records; her status needs_review"},
        ),
        ("qwen25_7b", pb.BASELINES, {}),
        ("exaone_8b", pb.BASELINES, {}),
    ],
)
def test_main_on_synthetic_trees(key, baselines, unavailable, trees, tmp_path):
    assert pair_main(key, tmp_path) == 0
    result, cells = read_result(tmp_path / "out")
    assert len(cells) == result["tests"]["m"] == len(pb.OURS) * len(baselines) * 2
    assert list(result["baselines"]["methods"]) == list(baselines)
    assert result["baselines"]["unavailable"] == unavailable
    rgb = cells["evidence_map", "plain_1024", "RGB"]
    # the engine baselines answer every question right; ours only rgb-0001
    assert (rgb["n"], rgb["baseline_only"], rgb["ours_only"]) == (8, 7, 0)
    report = (tmp_path / "out/pairs.md").read_text().splitlines()
    assert report.count(HEADER) == len(pb.OURS)
    if key == "qwen3_32b":
        checked = {
            m["input_hash_checked"] for m in result["baselines"]["methods"].values()
        }
        assert checked == {len(LABELS)}
        served = result["baselines"]["serving"]
        assert (served["host"], served["vllm"], served["max_num_seqs"]) == (
            LAUNCH[0],
            "0.17.1",
            8,
        )
        assert (
            "- Not paired: truthfulrag_label_free (no records; her status"
            " needs_review)." in " ".join(report)
        )
        # the origin names only her scored files that were compared
        assert "rescored to her per_question_engine.csv with no" in " ".join(report)
        assert "per_question_truthful.csv" not in " ".join(report)
    if key == "exaone_8b":
        methods = result["baselines"]["methods"]
        assert result["baselines"]["source"] == "replay"
        assert {m["input_hash_checked"] for m in methods.values()} == {len(LABELS)}
        assert methods["madam"]["receipt"].endswith("exaone_8b/full/engine_replay.json")
        # her server as her EXAONE launch records give it, not the Qwen3 one
        served = result["baselines"]["serving"]
        assert (served["host"], served["max_num_seqs"]) == (LAUNCH_EXAONE[0], 4)
        madam = cells["evidence_map", "madam", "RGB"]
        assert (madam["baseline_failed"], madam["baseline_answer_match"]) == (1, 7)
        truthful = cells["evidence_map", pb.TRUTHFUL_METHOD, "RGB"]
        assert (truthful["baseline_only"], truthful["ours_only"]) == (0, 1)
        text = " ".join(report)
        assert "replay receipt" in text and "Not paired" not in text
        assert (
            "rescored to her per_question_engine.csv and per_question_truthful.csv"
            " with no mismatch" in text
        )


def flip_engine_score(tree, supplement):
    path = tree / pb.XA / "qwen3_32b/per_question_engine.csv"
    rows = read_csv(path)
    rows[3]["answer_match"] = str(1 - int(rows[3]["answer_match"]))
    write_csv(path, rows)


def duplicate_engine_row(tree, supplement):
    path = tree / pb.XA / "qwen3_32b/per_question_engine.csv"
    rows = read_csv(path)
    write_csv(path, rows + rows[:1])


def change_input_hash(tree, supplement):
    path = tree / pb.MATRIX / "qwen3_32b/full/questions/madam/rgb-0002.json"
    path.write_text(
        json.dumps(record("rgb-0002", "madam", RIGHT, input_hash="digest-other"))
    )
    outputs = audited_outputs(tree, "madam")
    outputs[str(path.relative_to(tree))] = sha(path)
    audit(tree, "qwen3_32b", "madam", outputs)


def change_table_count(tree, supplement):
    rows = read_csv(supplement / pb.REFERENCE)
    rows[0]["answer_match"] = str(int(rows[0]["answer_match"]) - 1)
    write_csv(supplement / pb.REFERENCE, rows)
    sign(supplement)


def drop_every_audit(tree, supplement):
    for path in (tree / pb.XA / "method_audits/qwen3_32b").glob("*.json"):
        path.unlink()


def flip_truthful_score(tree, supplement):
    path = tree / pb.XA / "exaone_8b/per_question_truthful.csv"
    rows = read_csv(path)
    rows[2]["answer_match"] = str(1 - int(rows[2]["answer_match"]))
    write_csv(path, rows)


def miscount_engine_replay(tree, supplement):
    path = tree / pb.MATRIX / "exaone_8b/full/engine_replay.json"
    receipt = json.loads(path.read_text())
    receipt["counts"]["madam"]["failed"] = 0
    path.write_text(json.dumps(receipt))


def relaunch_truthful(tree, supplement):
    # her TruthfulRAG leg served at another max-num-seqs than her engine leg
    path = tree / pb.PLAN / "exaone_8b_truthful_launch.json"
    path.write_text(json.dumps(dict(args=LAUNCH_EXAONE[:-1] + ["8"], leg="truthful")))


def drop_every_replay(tree, supplement):
    for path in (tree / pb.MATRIX / "exaone_8b/full").glob("*_replay.json"):
        path.unlink()


@pytest.mark.parametrize(
    "key, change, reason",
    [
        ("qwen3_32b", flip_engine_score, "per_question_engine.csv differs"),
        ("qwen3_32b", duplicate_engine_row, "does not hold exactly"),
        ("qwen3_32b", change_input_hash, "input_hash is not our pinned input"),
        ("qwen25_7b", change_table_count, "75-row table differs"),
        ("qwen3_32b", drop_every_audit, "none of her baselines on qwen3_32b"),
        ("exaone_8b", flip_truthful_score, "per_question_truthful.csv differs"),
        ("exaone_8b", miscount_engine_replay, "engine_replay.json counts madam as"),
        ("exaone_8b", relaunch_truthful, "exaone_8b_truthful_launch.json launched"),
        ("exaone_8b", drop_every_replay, "none of her baselines on exaone_8b"),
    ],
    ids=[
        "flip",
        "duplicate",
        "input_hash",
        "table_count",
        "no_audit",
        "truthful_flip",
        "replay_count",
        "truthful_launch",
        "no_replay",
    ],
)
def test_main_refuses_on_synthetic_trees(key, change, reason, trees, tmp_path, capsys):
    change(*trees)
    assert pair_main(key, tmp_path) == 1
    err = capsys.readouterr().err
    assert err.startswith("refused:") and reason in err
    assert not (tmp_path / "out").exists()


def test_main_keeps_the_pairs_of_other_rows(trees, tmp_path, monkeypatch, capsys):
    """The default --out is the backbone's: pairing other rows there is refused, and
    the pairs already there are kept."""
    monkeypatch.setattr(rpb, "BASE", tmp_path)
    default = tmp_path / "analysis/pipeline-qwen3_32b/per_question.csv"
    write_csv(default, our_csv_rows({"rgb-0001"}))
    assert pb.main(["qwen3_32b"]) == 0
    pairs = tmp_path / "analysis/pairs/qwen3_32b/pairs.json"
    before = pairs.read_bytes()
    other = tmp_path / "analysis/qwen3_32b-other/per_question.csv"
    write_csv(other, our_csv_rows({"rgb-0002"}))
    capsys.readouterr()
    assert pb.main(["qwen3_32b", "--ours", str(other)]) == 1
    err = capsys.readouterr().err
    assert err.startswith("refused:") and str(pairs) in err and str(other) in err
    assert pairs.read_bytes() == before
    # the same rows again, also through a symlink, replace the pairs
    (tmp_path / "link").symlink_to(default.parent)
    assert (
        pb.main(["qwen3_32b", "--ours", str(tmp_path / "link/per_question.csv")]) == 0
    )
    assert pb.main(["qwen3_32b"]) == 0
    assert pairs.read_bytes() == before
    # other rows go to their own --out
    out = tmp_path / "analysis/pairs/qwen3_32b-other"
    assert pb.main(["qwen3_32b", "--ours", str(other), "--out", str(out)]) == 0
    assert json.loads((out / "pairs.json").read_text())["ours"]["path"] == str(other)


# ---- Real data (validation targets) ----

# Her engine baselines' answer match, ConflictBank-500 / RAMDocs / RGB (her
# analysis/external_matrix_20261124/<key>/summary_engine.csv).
MATRIX_TARGETS = {
    "qwen3_32b": dict(
        plain_1024=(131, 127, 79),
        madam=(109, 166, 87),
        self_reflection=(93, 140, 73),
        astute_structured1024=(120, 170, 76),
        faithfulrag_adaptation=(192, 88, 73),
        trust=(139, 49, 73),
        robust_keyword=(144, 57, 63),
    ),
    "qwen35_35b": dict(
        plain_1024=(116, 169, 77),
        madam=(106, 163, 63),
        self_reflection=(111, 170, 70),
        astute_structured1024=(99, 196, 82),
        faithfulrag_adaptation=(197, 116, 86),
        trust=(81, 69, 77),
        robust_keyword=(149, 62, 74),
    ),
}


@needs_her_tree
@pytest.mark.parametrize(
    "key, status", [("qwen3_32b", "needs_review"), ("qwen35_35b", "Queued")]
)
def test_matrix_baselines_reproduce_her_scores(key, status, scorer):
    run, labels, _ = scorer
    hashes = pb.input_hashes()
    records, receipts, unavailable = pb.matrix_baselines(key, labels, rpb.XIAOYI)
    assert unavailable == {"truthfulrag_label_free": f"no records; her status {status}"}
    for method, found in records.items():
        assert pb.check_records(found, method, labels, hashes) == 1100
    scored = pb.rescore(records, run.score, labels)
    pb.check_matrix_scores(scored, key, labels, rpb.XIAOYI)
    totals = {}
    for method, values in scored.items():
        for qid, v in values.items():
            counts = totals.setdefault((labels[qid]["dataset"], method), dict(n=0))
            counts["n"] += 1
            for name, value in v.items():
                counts[name] = counts.get(name, 0) + value
    with (rpb.XIAOYI / pb.XA / key / "summary_engine.csv").open() as f:
        summary = {(r["dataset"], r["method"]): r for r in csv.DictReader(f)}
    assert len(totals) == 21 and set(totals) == set(summary)
    for cell, counts in totals.items():
        assert [counts[c] for c in run.COUNTS] == [
            int(summary[cell][c]) for c in run.COUNTS
        ]
    for method, matches in MATRIX_TARGETS[key].items():
        assert tuple(totals[d, method]["answer_match"] for d in DATASETS) == matches
    if key == "qwen3_32b":
        failed = tuple(totals[d, "self_reflection"]["failed"] for d in DATASETS)
        assert failed == (149, 65, 6)


def read_result(out):
    result = json.loads((out / "pairs.json").read_text())
    cells = {(c["ours"], c["baseline"], c["dataset"]): c for c in result["cells"]}
    return result, cells


@needs_her_tree
@pytest.mark.parametrize(
    "key, status", [("qwen3_32b", "needs_review"), ("qwen35_35b", "Queued")]
)
def test_matrix_path_end_to_end(key, status, scorer, tmp_path, monkeypatch):
    """The path a new backbone takes once its rows are scored. Her side is real; our
    rows are synthetic (every other question right) and live in tmp_path only."""
    monkeypatch.chdir(tmp_path)
    _, labels, _ = scorer
    right = set(sorted(labels)[::2])
    rows = [
        dict(
            model=key,
            question_id=q,
            dataset=labels[q]["dataset"],
            method=method,
            answer_match=int(q in right),
            strict_set=0,
            labeled_wrong=0,
            failed=0,
            abstained=0,
        )
        for method in pb.OURS
        for q in labels
    ]
    write_csv(tmp_path / "per_question.csv", rows)
    assert pb.main([key, "--ours", "per_question.csv", "--out", "out"]) == 0
    result, cells = read_result(tmp_path / "out")
    assert result["ours"]["path"] == str(tmp_path / "per_question.csv")
    assert result["tests"]["m"] == len(cells) == 42
    assert result["baselines"]["unavailable"] == {
        "truthfulrag_label_free": f"no records; her status {status}"
    }
    served = result["baselines"]["serving"]
    assert (served["host"], served["vllm"], served["max_num_seqs"]) == (
        "wolf",
        "0.17.1",
        8,
    )
    assert result["ours"]["revision_checked"] is False
    assert result["ours"]["serving"] is None
    # b and c recounted from her own per_question_engine.csv, not the tool's rescoring
    with (rpb.XIAOYI / pb.XA / key / "per_question_engine.csv").open() as f:
        hers = {
            (r["method"], r["question_id"]): r["answer_match"] == "1"
            for r in csv.DictReader(f)
        }
    for (_, baseline, dataset), cell in cells.items():
        qids = [q for q, label in labels.items() if label["dataset"] == dataset]
        b = sum(hers[baseline, q] and q not in right for q in qids)
        c = sum(q in right and not hers[baseline, q] for q in qids)
        assert (cell["baseline_only"], cell["ours_only"]) == (b, c)
        assert cell["mcnemar_p"] == compare_runs.mcnemar(b, c)
    for baseline, matches in MATRIX_TARGETS[key].items():
        found = [cells["evidence_map", baseline, d] for d in DATASETS]
        assert tuple(c["baseline_answer_match"] for c in found) == matches
    report = (tmp_path / "out/pairs.md").read_text()
    assert "42 tests" in report
    assert f"truthfulrag_label_free (no records; her status {status})" in report


# Her Qwen2.5-7B baselines, ConflictBank-500 / RAMDocs / RGB: answer match and failed
# (the supplement's results/All_Full_Benchmark_Results.csv:7-52).
BASELINES_7B = dict(
    plain_1024=((165, 73, 48), (1, 0, 0)),
    madam=((126, 99, 75), (1, 15, 0)),
    self_reflection=((142, 79, 65), (77, 35, 3)),
    astute_structured1024=((115, 90, 69), (0, 0, 0)),
    faithfulrag_adaptation=((288, 60, 65), (0, 0, 0)),
    trust=((203, 36, 51), (0, 0, 0)),
    robust_keyword=((145, 49, 64), (0, 0, 0)),
    truthfulrag_label_free=((210, 63, 66), (0, 0, 0)),
)
# An independent pairing of the teammate rows' evidence_map: baseline only, ours
# only, McNemar p.
PAIRED_TEAMMATE = {
    ("plain_1024", "ConflictBank-500"): (97, 44, 9.48e-06),
    ("plain_1024", "RAMDocs"): (22, 90, 5.97e-11),
    ("plain_1024", "RGB"): (26, 19, 0.371),
    ("madam", "ConflictBank-500"): (70, 56, 0.247),
    ("madam", "RAMDocs"): (39, 81, 1.58e-04),
    ("madam", "RGB"): (38, 4, 5.65e-08),
    ("faithfulrag_adaptation", "ConflictBank-500"): (212, 36, 1.57e-31),
    ("faithfulrag_adaptation", "RAMDocs"): (22, 103, 1.0e-13),
    ("faithfulrag_adaptation", "RGB"): (39, 15, 0.0015),
    ("truthfulrag_label_free", "ConflictBank-500"): (151, 53, 4.26e-12),
    ("truthfulrag_label_free", "RAMDocs"): (25, 103, 1.93e-12),
    ("truthfulrag_label_free", "RGB"): (40, 15, 0.00102),
}


@needs_her_tree
def test_qwen25_7b_teammate_rows(tmp_path):
    assert pb.main(["qwen25_7b", "--ours", str(TEAMMATE), "--out", str(tmp_path)]) == 0
    result, cells = read_result(tmp_path)
    assert len(result["cells"]) == result["tests"]["m"] == 48
    assert result["baselines"]["source"] == "supplement"
    assert result["baselines"]["unavailable"] == {}
    assert result["ours"]["revision_checked"] is False
    for method in pb.OURS:
        for dataset, count in zip(DATASETS, (112, 141, 41)):
            assert cells[method, "plain_1024", dataset]["ours_answer_match"] == count
        for baseline, (matches, failed) in BASELINES_7B.items():
            found = [cells[method, baseline, d] for d in DATASETS]
            assert tuple(c["baseline_answer_match"] for c in found) == matches
            assert tuple(c["baseline_failed"] for c in found) == failed
    for (baseline, dataset), (b, c, p) in PAIRED_TEAMMATE.items():
        cell = cells["evidence_map", baseline, dataset]
        assert (cell["baseline_only"], cell["ours_only"]) == (b, c)
        assert f"{cell['mcnemar_p']:.3g}" == f"{p:.3g}"
    with (tmp_path / "pairs.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 48
    assert "48 tests" in (tmp_path / "pairs.md").read_text()


@needs_her_tree
@needs_records(QWEN25_MANIFEST)
def test_qwen25_7b_beast_rerun(tmp_path, monkeypatch):
    # beast's vLLM as the run's manifest records it, so its serving reads as beast's
    manifest = json.loads(QWEN25_MANIFEST.read_text())
    vllm = Path(manifest["protocol"]["runtime"]["vllm_binary"])
    monkeypatch.setitem(rpb.RUNTIMES["beast"], "vllm", vllm)
    assert pb.main(["qwen25_7b", "--out", str(tmp_path)]) == 0
    result, cells = read_result(tmp_path)
    assert result["ours"]["revision_checked"] is True
    assert result["ours"]["revision"] == "a09a35458c702b33eeacc393d103063234e8bc28"
    served = result["ours"]["serving"]
    assert (served["host"], served["vllm"], served["max_num_seqs"]) == (
        "beast",
        "0.32.0",
        1,
    )
    assert result["baselines"]["serving"] is None
    for method, counts in [
        ("evidence_map", (115, 141, 39)),
        ("evidence_map_memory", (112, 142, 39)),
    ]:
        found = tuple(cells[method, "madam", d]["ours_answer_match"] for d in DATASETS)
        assert found == counts
    for dataset, (b, c, p) in [
        ("ConflictBank-500", (99, 49, 4.83e-05)),
        ("RAMDocs", (24, 92, 1.42e-10)),
        ("RGB", (27, 18, 0.233)),
    ]:
        cell = cells["evidence_map", "plain_1024", dataset]
        assert (cell["baseline_only"], cell["ours_only"]) == (b, c)
        assert f"{cell['mcnemar_p']:.3g}" == f"{p:.3g}"


# Her EXAONE-7.8B baselines, ConflictBank-500 / RAMDocs / RGB: answer match (her
# analysis/external_matrix_20261124/exaone_8b/summary_engine.csv and
# summary_truthful.csv). She has no method audits on this backbone.
EXAONE_TARGETS = dict(
    plain_1024=(179, 56, 52),
    madam=(140, 50, 54),
    self_reflection=(116, 46, 54),
    astute_structured1024=(138, 62, 46),
    faithfulrag_adaptation=(280, 60, 54),
    trust=(163, 40, 36),
    robust_keyword=(67, 39, 40),
    truthfulrag_label_free=(232, 57, 64),
)
# A provisional pairing of the EXAONE-7.8B evidence_map rows with her seven engine
# baselines, read from her per_question_engine.csv: baseline only, ours only, McNemar
# p.
PAIRED_EXAONE = {
    ("plain_1024", "ConflictBank-500"): (122, 68, 0.000109),
    ("plain_1024", "RAMDocs"): (24, 104, 4.58e-13),
    ("plain_1024", "RGB"): (34, 6, 8.36e-06),
    ("madam", "ConflictBank-500"): (98, 83, 0.298),
    ("madam", "RAMDocs"): (25, 111, 3.94e-14),
    ("madam", "RGB"): (35, 5, 1.38e-06),
    ("self_reflection", "ConflictBank-500"): (83, 92, 0.545),
    ("self_reflection", "RAMDocs"): (23, 113, 1.82e-15),
    ("self_reflection", "RGB"): (37, 7, 5.3e-06),
    ("astute_structured1024", "ConflictBank-500"): (92, 79, 0.359),
    ("astute_structured1024", "RAMDocs"): (32, 106, 1.87e-10),
    ("astute_structured1024", "RGB"): (32, 10, 0.000941),
    ("faithfulrag_adaptation", "ConflictBank-500"): (192, 37, 1.98e-26),
    ("faithfulrag_adaptation", "RAMDocs"): (24, 100, 3.19e-12),
    ("faithfulrag_adaptation", "RGB"): (34, 4, 6.04e-07),
    ("trust", "ConflictBank-500"): (110, 72, 0.00594),
    ("trust", "RAMDocs"): (19, 115, 6.14e-18),
    ("trust", "RGB"): (23, 11, 0.0576),
    ("robust_keyword", "ConflictBank-500"): (47, 105, 2.9e-06),
    ("robust_keyword", "RAMDocs"): (20, 117, 7.16e-18),
    ("robust_keyword", "RGB"): (29, 13, 0.0195),
}


@needs_her_tree
def test_replay_baselines_reproduce_her_exaone_scores(scorer):
    run, labels, _ = scorer
    hashes = pb.input_hashes()
    records, receipts, unavailable = pb.replay_baselines(
        "exaone_8b", labels, rpb.XIAOYI
    )
    assert unavailable == {} and list(records) == list(pb.BASELINES)
    for method, found in records.items():
        assert pb.check_records(found, method, labels, hashes) == 1100
    scored = pb.rescore(records, run.score, labels)
    pb.check_matrix_scores(scored, "exaone_8b", labels, rpb.XIAOYI)
    totals = {}
    for method, values in scored.items():
        for qid, v in values.items():
            counts = totals.setdefault((labels[qid]["dataset"], method), dict(n=0))
            counts["n"] += 1
            for name, value in v.items():
                counts[name] = counts.get(name, 0) + value
    summary = {}
    for leg in pb.LEGS:
        with (rpb.XIAOYI / pb.XA / "exaone_8b" / f"summary_{leg}.csv").open() as f:
            summary.update({(r["dataset"], r["method"]): r for r in csv.DictReader(f)})
    assert len(totals) == 24 and set(totals) == set(summary)
    for cell, counts in totals.items():
        assert [counts[c] for c in run.COUNTS] == [
            int(summary[cell][c]) for c in run.COUNTS
        ]
    for method, matches in EXAONE_TARGETS.items():
        assert tuple(totals[d, method]["answer_match"] for d in DATASETS) == matches
    failed = {
        m: tuple(totals[d, m]["failed"] for d in DATASETS)
        for m in ("self_reflection", pb.TRUTHFUL_METHOD)
    }
    assert failed == {
        "self_reflection": (183, 234, 12),
        pb.TRUTHFUL_METHOD: (26, 33, 4),
    }


@needs_her_tree
@needs_the_exaone_runs_tree
@needs_records(EXAONE_MANIFEST)
def test_exaone_8b_pairs(scorer, tmp_path):
    """Our committed EXAONE-7.8B rows against all eight of her baselines on the same
    checkpoint, both sides served by her vLLM 0.17.1 on wolf with max-num-seqs 4."""
    _, labels, _ = scorer
    assert pb.main(["exaone_8b", "--out", str(tmp_path)]) == 0
    result, cells = read_result(tmp_path)
    assert len(result["cells"]) == result["tests"]["m"] == 48
    ours, baselines = result["ours"], result["baselines"]
    assert baselines["source"] == "replay" and baselines["unavailable"] == {}
    assert list(baselines["methods"]) == list(pb.BASELINES)
    assert {m["input_hash_checked"] for m in baselines["methods"].values()} == {1100}
    assert ours["revision_checked"] is True
    assert ours["revision"] == baselines["revision"]
    assert ours["revision"] == "f2699f35d5b4ba511ab93826c22bd07370296b5c"
    for served in (ours["serving"], baselines["serving"]):
        assert (served["host"], served["vllm"], served["max_num_seqs"]) == (
            "wolf",
            "0.17.1",
            4,
        )
    # b and c recounted from both sides' own scored files, not the tool's rescoring
    hers = {}
    for leg in pb.LEGS:
        with (rpb.XIAOYI / pb.XA / "exaone_8b" / f"per_question_{leg}.csv").open() as f:
            hers.update(
                {
                    (r["method"], r["question_id"]): r["answer_match"] == "1"
                    for r in csv.DictReader(f)
                }
            )
    with (BASE / "analysis/pipeline-exaone_8b/per_question.csv").open() as f:
        mine = {
            (r["method"], r["question_id"]): r["answer_match"] == "1"
            for r in csv.DictReader(f)
        }
    for (method, baseline, dataset), cell in cells.items():
        qids = [q for q, label in labels.items() if label["dataset"] == dataset]
        b = sum(hers[baseline, q] and not mine[method, q] for q in qids)
        c = sum(mine[method, q] and not hers[baseline, q] for q in qids)
        assert (cell["baseline_only"], cell["ours_only"]) == (b, c)
        assert cell["mcnemar_p"] == compare_runs.mcnemar(b, c)
    for method in pb.OURS:
        found = tuple(
            cells[method, "plain_1024", d]["ours_answer_match"] for d in DATASETS
        )
        assert found == (125, 136, 24)
        for baseline, matches in EXAONE_TARGETS.items():
            found = [cells[method, baseline, d] for d in DATASETS]
            assert tuple(c["baseline_answer_match"] for c in found) == matches
    for (baseline, dataset), (b, c, p) in PAIRED_EXAONE.items():
        cell = cells["evidence_map", baseline, dataset]
        assert (cell["baseline_only"], cell["ours_only"]) == (b, c)
        assert f"{cell['mcnemar_p']:.3g}" == f"{p:.3g}"
    report = (tmp_path / "pairs.md").read_text()
    assert "48 tests" in report and "Not paired" not in report
    assert "per_question_engine.csv and per_question_truthful.csv" in report
