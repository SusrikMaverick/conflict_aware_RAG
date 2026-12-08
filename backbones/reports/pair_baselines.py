"""Pair our pipeline's scored rows with Xiaoyi's baselines on the same backbone.

For one backbone: each of our methods (evidence_map, evidence_map_memory) against each
of her external baselines, question by question on the same 1,100 questions. Her
records are rescored with the pinned answer_boundary_v2 scorer, and the rescoring must
reproduce her own scored files before anything is paired. Per dataset, a cell gives n,
answer match on each side, the questions only the baseline got right (b) and only ours
got right (c), and the exact two-sided McNemar p on b and c, uncorrected.

    python reports/pair_baselines.py BACKBONE [--ours PER_QUESTION_CSV] [--out DIR]

BACKBONE is her key: qwen3_32b or qwen35_35b (her external matrix, under her method
audits), exaone_8b (her external matrix, under her runner's leg replay receipts), or
qwen25_7b (the supplement's copy of her historical runs). --ours defaults to
analysis/pipeline-BACKBONE/per_question.csv and --out to analysis/pairs/BACKBONE, which
gets pairs.csv, pairs.md and pairs.json; a pairs.json already there must pair the same
--ours file. Exit 0 when done, 1 when refused (nothing written).
"""

import argparse
import collections
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compare_runs import OUTCOME, mcnemar  # noqa: E402

import run_pipeline_backbone as rpb  # noqa: E402

OURS = ("evidence_map", "evidence_map_memory")
# Her protocol's order (planning/external_matrix_20261124/protocol.json:53-62). Her
# engine runs the first seven; TruthfulRAG is a separate graph workflow.
BASELINES = (
    "plain_1024",
    "madam",
    "self_reflection",
    "astute_structured1024",
    "faithfulrag_adaptation",
    "trust",
    "robust_keyword",
    "truthfulrag_label_free",
)
ENGINE, TRUTHFUL_METHOD = BASELINES[:-1], BASELINES[-1]
# Her runner scores each leg into its own per_question_<leg>.csv
# (work/external_matrix.py:223)
LEGS = {"engine": ENGINE, "truthful": (TRUTHFUL_METHOD,)}
# Where her records of each backbone are: her external matrix, or for Qwen2.5-7B the
# git-tracked supplement's copy of the historical runs behind the 75-row table. Her
# matrix has method audits for the Qwen3 backbones only; EXAONE-7.8B has her runner's
# leg replay receipts.
SOURCES = {
    "qwen3_32b": "matrix",
    "qwen35_35b": "matrix",
    "qwen25_7b": "supplement",
    "exaone_8b": "replay",
}
# The statuses her runner's verify() counts as failed (work/external_matrix.py:163)
FAILED = ("error", "parse_error")
# In her tree (rpb.XIAOYI)
MATRIX = Path("runs/external_matrix_20261124")
XA = Path("analysis/external_matrix_20261124")
PLAN = Path("planning/external_matrix_20261124")
PROTOCOL = PLAN / "protocol.json"
# In the supplement (rpb.SUPPLEMENT), as its manifest.json names them
PREDICTIONS = (
    rpb.CORE.relative_to(rpb.SUPPLEMENT) / "data/baselines/predictions.jsonl.gz"
)
TRUTHFUL = Path("source/runs/truthful_20261112/outputs")
REFERENCE = Path("results/All_Full_Benchmark_Results.csv")
REFERENCE_MODEL = "Qwen2.5-7B-Instruct"
# The header of the runner's per_question.csv (run_pipeline_backbone.py score())
HEADER = ["model", "question_id", "dataset", "method", *OUTCOME]
ALPHA = 0.05


def scorer():
    """The pinned scorer, set up as the runner's score step sets it up
    (run_pipeline_backbone.py score()): (run.py's module, labels, scorer files)."""
    rpb.check_pins(rpb.SCORE_PINS)
    # run.py puts CORE first on sys.path and imports its evaluation (run.py:13-17).
    run = rpb.load_module("supplement_run", rpb.TABLE)
    import evaluation
    import src.metrics

    files = dict(evaluation_file=evaluation.__file__, metrics_file=src.metrics.__file__)
    if not all(
        Path(f).resolve().is_relative_to(rpb.CORE.resolve()) for f in files.values()
    ):
        raise rpb.Refuse(f"the scorer must come from {rpb.CORE}: {files}")
    return run, json.loads(rpb.LABELS.read_text()), files


def input_hashes():
    """Our pinned inputs' per-question digests, which her records carry as input_hash
    (teammate_run.digest of the same row)."""
    rpb.check_pins({rpb.INPUTS: rpb.RUN_PINS[rpb.INPUTS]})
    return {row["question_id"]: rpb.digest(row) for row in rpb.load_inputs()}


def differences(ids, labels):
    """How a set of question ids differs from the labels' set; None if it does not."""
    missing, unknown = sorted(set(labels) - ids), sorted(ids - set(labels))
    if not missing and not unknown:
        return None
    return (
        f"the question set differs from the labels: {len(missing)} missing"
        f" {missing[:3]}, {len(unknown)} unknown {unknown[:3]}"
    )


def twice(ids):
    return sorted(q for q, n in collections.Counter(ids).items() if n > 1)


def check_records(records, method, labels, hashes):
    """Refuse a baseline's records unless they are one record of `method` per labelled
    question, with a list of strings as answers and, where a record has an input_hash,
    our pinned input. Returns how many records had their input_hash checked."""
    where = f"baseline {method}"
    other = sorted({r["method"] for r in records} - {method})
    if other:
        raise rpb.Refuse(f"{where}: records of another method: {other}")
    ids = [r["question_id"] for r in records]
    if twice(ids):
        raise rpb.Refuse(f"{where}: duplicate question ids: {twice(ids)[:5]}")
    problem = differences(set(ids), labels)
    if problem:
        raise rpb.Refuse(f"{where}: {problem}")
    bad = [
        r["question_id"]
        for r in records
        if not isinstance(r["accepted_answers"], list)
        or not all(isinstance(a, str) for a in r["accepted_answers"])
    ]
    if bad:
        raise rpb.Refuse(
            f"{where}: accepted_answers is not a list of strings: {bad[:5]}"
        )
    hashed = [r for r in records if "input_hash" in r]
    changed = [
        r["question_id"] for r in hashed if r["input_hash"] != hashes[r["question_id"]]
    ]
    if changed:
        raise rpb.Refuse(
            f"{where}: input_hash is not our pinned input's: {changed[:5]}"
        )
    return len(hashed)


def matrix_baselines(key, labels, tree):
    """Her external-matrix records of `key`, by method: (records, receipts,
    unavailable). A method is paired only under her complete exact-replay audit, as her
    receipt_valid rule (work/audit_external_method.py:22-35) checks it: its folder
    holds exactly the audited files, and every file the audit hashed (her code, plan,
    inputs, requests and these outputs) still has its sha256. A method with no records
    folder, or with records but no audit (her TruthfulRAG leg writes its records one at
    a time and no method audit, work/external_matrix.py:151,206), is unavailable, with
    her status from Model_Method_Matrix.csv. An audit that fails is refused."""
    with (tree / XA / "Model_Method_Matrix.csv").open(newline="") as f:
        matrix = {r["method"]: r for r in csv.DictReader(f) if r["model"] == key}
    records, receipts, unavailable = {}, {}, {}
    for method in BASELINES:
        folder = tree / MATRIX / key / "full/questions" / method
        path = tree / XA / "method_audits" / key / f"{method}.json"
        row = matrix.get(method)
        status = f"her status {row['status']}" if row else "not in her matrix"
        if not folder.is_dir():
            if row is None or row["verified_complete"] == "True":
                raise rpb.Refuse(
                    f"{folder} is absent, but her Model_Method_Matrix.csv says"
                    f" {key} {method} is verified complete or does not list it"
                )
            unavailable[method] = f"no records; {status}"
            continue
        if not path.exists():
            unavailable[method] = f"records but no method audit; {status}"
            continue
        receipt = json.loads(path.read_text())
        if not (
            receipt.get("complete") is True
            and receipt.get("network_disabled_exact_replay") is True
            and receipt.get("questions") == len(labels)
            and receipt.get("model") == key
            and receipt.get("method") == method
        ):
            raise rpb.Refuse(f"{path} is not a valid audit of {key} {method}")
        audited = receipt["output_file_hashes"]
        paths = sorted(folder.glob("*.json"))
        if {str(p.relative_to(tree)) for p in paths} != set(audited):
            raise rpb.Refuse(f"{folder}: not the audited file set of {path}")
        changed = [
            name
            for name, expected in receipt["file_hashes"].items()
            if not (tree / name).is_file() or rpb.sha256(tree / name) != expected
        ]
        if changed:
            raise rpb.Refuse(
                f"{len(changed)} files changed or missing since her audit {path}:"
                f" {changed[:3]}"
            )
        found = []
        for p in paths:
            data = p.read_bytes()
            if hashlib.sha256(data).hexdigest() != audited[str(p.relative_to(tree))]:
                raise rpb.Refuse(f"{p} changed since her audit {path}")
            r = json.loads(data)
            if r.get("question_id") != p.stem:
                raise rpb.Refuse(f"{p}: file name is not its question_id")
            found.append(r)
        records[method] = found
        receipts[method] = dict(
            path=str(folder),
            records=len(found),
            receipt=str(path),
            receipt_sha256=rpb.sha256(path),
        )
    return records, receipts, unavailable


def replay_baselines(key, labels, tree):
    """Her external-matrix records of `key` under her runner's own receipts, for a
    backbone with no method audits: (records, receipts, unavailable). Her runner writes
    a leg's <leg>_replay.json only once it has replayed the whole leg from its saved
    responses and verify() has found one record per question
    (work/external_matrix.py:157-171, :206): the engine replay re-runs every record and
    matches it exactly (:194-195), the TruthfulRAG replay reuses its saved graphs and
    outputs and checks request integrity only (her protocol.json `replay`). A method is
    paired only if its leg's receipt is complete for every labelled question; without
    one it is unavailable, with her status from Model_Method_Matrix.csv. A receipt
    whose n or failed (her verify() count) for a method is not its records' now is
    refused. Her receipts hash no file, so each method's records_sha256 keeps the
    sha256 of the JSON of {file name: sha256 of its bytes}, keys sorted."""
    with (tree / XA / "Model_Method_Matrix.csv").open(newline="") as f:
        matrix = {r["method"]: r for r in csv.DictReader(f) if r["model"] == key}
    records, receipts, unavailable = {}, {}, {}
    for leg, methods in LEGS.items():
        path = tree / MATRIX / key / "full" / f"{leg}_replay.json"
        receipt = json.loads(path.read_text()) if path.is_file() else {}
        whole = receipt.get("questions") == len(labels)
        complete = receipt.get("complete") is True and whole
        for method in methods:
            if not complete:
                row = matrix.get(method)
                status = f"her status {row['status']}" if row else "not in her matrix"
                unavailable[method] = f"no complete {path.name}; {status}"
                continue
            folder = tree / MATRIX / key / "full/questions" / method
            found, hashes = [], {}
            for p in sorted(folder.glob("*.json")):
                data = p.read_bytes()
                hashes[p.name] = hashlib.sha256(data).hexdigest()
                r = json.loads(data)
                if r.get("question_id") != p.stem:
                    raise rpb.Refuse(f"{p}: file name is not its question_id")
                found.append(r)
            counts = dict(
                n=len(found), failed=sum(r.get("status") in FAILED for r in found)
            )
            expected = receipt.get("counts", {}).get(method)
            if expected != counts:
                raise rpb.Refuse(
                    f"{path} counts {method} as {expected}; its records now: {counts}"
                )
            records[method] = found
            digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode())
            receipts[method] = dict(
                path=str(folder),
                records=len(found),
                receipt=str(path),
                receipt_sha256=rpb.sha256(path),
                records_sha256=digest.hexdigest(),
            )
    return records, receipts, unavailable


def packaged(supplement, manifest, path):
    """A supplement file's bytes, refused unless their sha256 is the file's
    manifest.json entry (the check of run.py verify(), run.py:113-119)."""
    data = path.read_bytes()
    name = str(path.relative_to(supplement))
    if manifest.get(name) != hashlib.sha256(data).hexdigest():
        raise rpb.Refuse(f"{path} does not match the supplement's manifest.json")
    return data


def supplement_baselines(supplement):
    """Her Qwen2.5-7B baselines from the supplement, every file as its manifest.json
    pins it: the 7 engine baselines in predictions.jsonl.gz (one line per question and
    method) and TruthfulRAG's prediction.json in one folder per question."""
    receipt = supplement / "manifest.json"
    manifest = json.loads(receipt.read_text())
    records = {method: [] for method in ENGINE}
    data = gzip.decompress(packaged(supplement, manifest, supplement / PREDICTIONS))
    for line in data.decode().splitlines():
        r = json.loads(line)
        if r["method"] not in records:
            raise rpb.Refuse(f"{PREDICTIONS}: a record of method {r['method']!r}")
        records[r["method"]].append(r)
    listed = {
        name
        for name in manifest
        if Path(name).name == "prediction.json" and Path(name).parent.parent == TRUTHFUL
    }
    paths = sorted((supplement / TRUTHFUL).glob("*/prediction.json"))
    if {str(p.relative_to(supplement)) for p in paths} != listed:
        raise rpb.Refuse(f"{supplement / TRUTHFUL}: not the files manifest.json lists")
    records[TRUTHFUL_METHOD] = []
    for p in paths:
        r = json.loads(packaged(supplement, manifest, p))
        if r.get("question_id") != p.parent.name:
            raise rpb.Refuse(f"{p}: its question_id is not its folder's name")
        records[TRUTHFUL_METHOD].append(r)
    receipts = {
        method: dict(
            path=str(
                supplement / (TRUTHFUL if method == TRUTHFUL_METHOD else PREDICTIONS)
            ),
            records=len(found),
            receipt=str(receipt),
            receipt_sha256=rpb.sha256(receipt),
        )
        for method, found in records.items()
    }
    return records, receipts, {}


def rescore(records, score, labels):
    """{method: {question_id: the scorer's five values}}."""
    return {
        method: {
            r["question_id"]: score(
                r["accepted_answers"],
                r["status"],
                labels[r["question_id"]]["groups"],
                labels[r["question_id"]]["wrong_groups"],
            )
            for r in found
        }
        for method, found in records.items()
    }


def check_matrix_scores(scored, key, labels, tree):
    """Refuse unless the rescoring reproduces her scored files, each paired method
    against its own leg's per_question_<leg>.csv: exactly its (method, question) rows,
    each with the label's dataset and all five values. The rows of a method not paired
    here are not compared."""
    for leg, methods in LEGS.items():
        paired = [m for m in methods if m in scored]
        if not paired:
            continue
        path = tree / XA / key / f"per_question_{leg}.csv"
        if not path.is_file():
            raise rpb.Refuse(f"{path} is absent: no {leg} scores of hers to compare")
        with path.open(newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["method"] in paired]
        theirs = {(r["method"], r["question_id"]): r for r in rows}
        mine = {(m, q): v for m in paired for q, v in scored[m].items()}
        if len(theirs) != len(rows) or set(theirs) != set(mine):
            raise rpb.Refuse(f"{path} does not hold exactly the paired records")
        wrong = [
            cell
            for cell, v in sorted(mine.items())
            if theirs[cell]["model"] != key
            or theirs[cell]["dataset"] != labels[cell[1]]["dataset"]
            or any(theirs[cell][name] != str(v[name]) for name in OUTCOME)
        ]
        if wrong:
            raise rpb.Refuse(f"{path} differs from the rescoring on {wrong[:5]}")


def check_supplement_scores(scored, labels, run, supplement):
    """Refuse unless the rescored counts are the supplement's 75-row table (its
    Qwen2.5-7B-Instruct rows, as run.py rescore() checks them): n and all five values
    per dataset and baseline."""
    manifest = json.loads((supplement / "manifest.json").read_text())
    text = packaged(supplement, manifest, supplement / REFERENCE).decode()
    reference = {
        (r["dataset"], r["method"]): r
        for r in csv.DictReader(text.splitlines())
        if r["model"] == REFERENCE_MODEL
    }
    for method, values in scored.items():
        totals = collections.defaultdict(collections.Counter)
        for qid, v in values.items():
            totals[labels[qid]["dataset"]].update(n=1, **v)
        for dataset, counts in sorted(totals.items()):
            name = run.NAMES[method]
            row = reference.get((dataset, name))
            if row is None or row["metric"] != run.METRIC_VERSION:
                raise rpb.Refuse(f"the 75-row table has no row for {dataset} {name}")
            wrong = [
                f"{c} {row[c]} in the table, {counts[c]} rescored"
                for c in run.COUNTS
                if int(row[c]) != counts[c]
            ]
            if wrong:
                raise rpb.Refuse(
                    f"the 75-row table differs on {dataset} {name}: {wrong}"
                )


def our_rows(path, key, labels):
    """Our scored rows from the runner's per_question.csv, {method: {question_id:
    values}}: its header, every row of backbone `key`, only our methods, and per
    method one row per labelled question with the label's dataset."""
    with Path(path).open(newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if reader.fieldnames != HEADER:
        raise rpb.Refuse(f"{path}: header {reader.fieldnames}, not the runner's")
    models = sorted({r["model"] for r in rows})
    if models != [key]:
        raise rpb.Refuse(f"{path}: rows of model {models}, where {key} is paired")
    methods = {r["method"] for r in rows}
    if not methods <= set(OURS):
        raise rpb.Refuse(f"{path}: methods {sorted(methods)}; ours are {list(OURS)}")
    ours = {}
    for method in (m for m in OURS if m in methods):
        found = [r for r in rows if r["method"] == method]
        ids = [r["question_id"] for r in found]
        where = f"{path}: {method}"
        if twice(ids):
            raise rpb.Refuse(f"{where}: duplicate question ids: {twice(ids)[:5]}")
        problem = differences(set(ids), labels)
        if problem:
            raise rpb.Refuse(f"{where}: {problem}")
        wrong = [q for q, r in zip(ids, found) if r["dataset"] != labels[q]["dataset"]]
        if wrong:
            raise rpb.Refuse(f"{where}: not the label's dataset: {wrong[:5]}")
        bad = [q for q, r in zip(ids, found) if {r[v] for v in OUTCOME} - {"0", "1"}]
        if bad:
            raise rpb.Refuse(f"{where}: values other than 0 or 1: {bad[:5]}")
        ours[method] = {q: {v: int(r[v]) for v in OUTCOME} for q, r in zip(ids, found)}
    return ours


def our_manifest(ours_path):
    """The run_manifest.json of the run behind a per_question.csv, through the
    score_receipt.json beside it (its `out`, relative to this repo unless absolute);
    None when either is missing, as for the teammate 7B rows."""
    receipt = Path(ours_path).parent / "score_receipt.json"
    if not receipt.exists():
        return None
    out = Path(json.loads(receipt.read_text())["out"])
    manifest = (out if out.is_absolute() else rpb.BASE / out) / "run_manifest.json"
    return manifest if manifest.exists() else None


def revisions(key, manifest, tree):
    """The checkpoint revision on each side: hers from her protocol.json, ours from
    our run's manifest (None without one). Refused when both exist and differ."""
    hers = json.loads((tree / PROTOCOL).read_text())["models"][key]["revision"]
    if manifest is None:
        return dict(ours=None, baselines=hers, checked=False)
    ours = json.loads(Path(manifest).read_text())["protocol"]["backbone"]["revision"]
    if ours != hers:
        raise rpb.Refuse(f"revision {ours} in {manifest}, {hers} in her protocol.json")
    return dict(ours=ours, baselines=hers, checked=True)


def serving(binary, version, argv, record):
    """How a server ran, from its launch record: the host (named by its vLLM binary
    in the runner's RUNTIMES), the vLLM version and max-num-seqs."""
    hosts = [name for name, r in rpb.RUNTIMES.items() if str(r["vllm"]) == binary]
    return dict(
        host=hosts[0] if hosts else binary,
        vllm=version,
        max_num_seqs=int(rpb.flag(argv, "--max-num-seqs")),
        record=str(record),
    )


def pair(ours, scored, labels, names):
    """One cell per our method, baseline and dataset: n, answer match and failed on
    each side, baseline_only (b: the baseline right, ours wrong), ours_only (c: ours
    right, the baseline wrong) and the exact two-sided McNemar p on b and c."""
    datasets = sorted({label["dataset"] for label in labels.values()})
    cells = []
    for method in (m for m in OURS if m in ours):
        for baseline in (b for b in BASELINES if b in scored):
            for dataset in datasets:
                pairs = [
                    (ours[method][q], scored[baseline][q])
                    for q, label in labels.items()
                    if label["dataset"] == dataset
                ]
                n = len(pairs)
                mine = sum(o["answer_match"] for o, _ in pairs)
                hers = sum(h["answer_match"] for _, h in pairs)
                b = sum(h["answer_match"] > o["answer_match"] for o, h in pairs)
                c = sum(o["answer_match"] > h["answer_match"] for o, h in pairs)
                cells.append(
                    dict(
                        ours=method,
                        baseline=baseline,
                        baseline_name=names[baseline],
                        dataset=dataset,
                        n=n,
                        ours_answer_match=mine,
                        ours_pct=100 * mine / n,
                        baseline_answer_match=hers,
                        baseline_pct=100 * hers / n,
                        baseline_only=b,
                        ours_only=c,
                        mcnemar_p=mcnemar(b, c),
                        ours_failed=sum(o["failed"] for o, _ in pairs),
                        baseline_failed=sum(h["failed"] for _, h in pairs),
                    )
                )
    return cells


def build(key, ours_path, tree, supplement):
    """Every check, then the cells: the whole result, or Refuse before any output.
    `tree` is Xiaoyi's tree and `supplement` the supplement (main passes rpb.XIAOYI and
    rpb.SUPPLEMENT)."""
    if key not in SOURCES:
        raise rpb.Refuse(f"no Xiaoyi baselines for {key!r}; hers: {sorted(SOURCES)}")
    ours_path = Path(ours_path).absolute()
    if not ours_path.is_file():
        raise rpb.Refuse(f"{ours_path} does not exist; score the pipeline run first")
    if tree is None:
        raise rpb.Refuse(
            "set XIAOYI_TREE to Xiaoyi's course tree, which holds her runs"
        )
    if not tree.is_dir():
        raise rpb.Refuse(f"{tree} is unreadable here (her tree is on wolf)")
    run, labels, files = scorer()
    hashes = input_hashes()
    ours = our_rows(ours_path, key, labels)
    manifest = our_manifest(ours_path)
    revision = revisions(key, manifest, tree)
    source = SOURCES[key]
    if source == "supplement":
        records, receipts, unavailable = supplement_baselines(supplement)
    else:
        her = matrix_baselines if source == "matrix" else replay_baselines
        records, receipts, unavailable = her(key, labels, tree)
    if not records:
        raise rpb.Refuse(f"none of her baselines on {key} can be paired: {unavailable}")
    for method, found in records.items():
        checked = check_records(found, method, labels, hashes)
        receipts[method]["input_hash_checked"] = checked
    scored = rescore(records, run.score, labels)
    if source == "supplement":
        check_supplement_scores(scored, labels, run, supplement)
    else:
        check_matrix_scores(scored, key, labels, tree)
    cells = pair(ours, scored, labels, run.NAMES)
    ours_serving = hers_serving = None
    if manifest:
        protocol = json.loads(manifest.read_text())["protocol"]
        runtime = protocol["runtime"]
        ours_serving = serving(
            runtime["vllm_binary"],
            runtime["vllm_version"],
            protocol["server_argv_masked"],
            manifest,
        )
    if source != "supplement":
        launch = tree / PLAN / f"{key}_engine_launch.json"
        argv = json.loads(launch.read_text())["args"]
        if TRUTHFUL_METHOD in records:
            # one server for her side: her TruthfulRAG leg's launch must be the same
            other = tree / PLAN / f"{key}_truthful_launch.json"
            if json.loads(other.read_text())["args"] != argv:
                raise rpb.Refuse(f"{other} launched her server otherwise than {launch}")
        version = json.loads((tree / PROTOCOL).read_text())["runtime"]
        hers_serving = serving(argv[0], version.removeprefix("vLLM"), argv, launch)
    return dict(
        backbone=key,
        metric_version=run.METRIC_VERSION,
        scorer=dict(files, labels_file=str(rpb.LABELS)),
        ours=dict(
            path=str(ours_path),
            sha256=rpb.sha256(ours_path),
            methods=list(ours),
            revision=revision["ours"],
            revision_checked=revision["checked"],
            manifest=str(manifest) if manifest else None,
            serving=ours_serving,
        ),
        baselines=dict(
            source=source,
            revision=revision["baselines"],
            methods=receipts,
            unavailable=unavailable,
            serving=hers_serving,
        ),
        tests=dict(m=len(cells), alpha=ALPHA, bonferroni=ALPHA / len(cells)),
        cells=cells,
    )


def served(side, how, missing):
    if how is None:
        return f"{side} {missing}"
    return (
        f"{side} vLLM {how['vllm']} on {how['host']},"
        f" max-num-seqs {how['max_num_seqs']}"
    )


def table(result):
    """The markdown report: a table per our method, then the test count, the unpaired
    baselines, the revision check and how each side was served."""
    ours, baselines, tests = result["ours"], result["baselines"], result["tests"]
    lines = [f"# {result['backbone']}: our pipeline vs Xiaoyi's baselines, paired", ""]
    for method in ours["methods"]:
        lines += [
            f"## {method}",
            "",
            "| Baseline | Dataset | n | Ours answer match | Baseline answer match"
            " | Baseline only | Ours only | McNemar p |",
            "|---|---|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {c['baseline_name']} | {c['dataset']} | {c['n']}"
            f" | {c['ours_answer_match']} ({c['ours_pct']:.1f}%)"
            f" | {c['baseline_answer_match']} ({c['baseline_pct']:.1f}%)"
            f" | {c['baseline_only']} | {c['ours_only']} | {c['mcnemar_p']:.3g} |"
            for c in result["cells"]
            if c["ours"] == method
        ]
        lines.append("")
    compared = " and ".join(
        f"per_question_{leg}.csv"
        for leg, methods in LEGS.items()
        if set(methods) & set(baselines["methods"])
    )
    origin = {
        "matrix": "her external-matrix records, each method under its exact-replay"
        f" audit with every file it hashed unchanged, rescored to her {compared} with"
        " no mismatch",
        "replay": "her external-matrix records (no method audits on this backbone),"
        " each leg under her runner's complete replay receipt with every method's"
        " counts equal to its records' (the engine replay matched every record"
        " exactly; the TruthfulRAG replay reused its saved graphs and outputs and"
        f" checked request integrity only), rescored to her {compared} with no"
        " mismatch",
        "supplement": "the supplement's copy, as its manifest.json pins it, rescored"
        " to the 75-row table's counts with no mismatch",
    }[baselines["source"]]
    lines.append(
        f"Answer match ({result['metric_version']}) on the same questions; Baseline"
        " only: the baseline right and ours wrong; Ours only: the reverse. Exact"
        f" two-sided McNemar p on those two counts, uncorrected: {tests['m']} tests"
        f" here, Bonferroni threshold {tests['alpha']}/{tests['m']} ="
        f" {tests['bonferroni']:.3g}. Failed answers per side are in pairs.csv."
    )
    lines += ["", f"- Ours: `{ours['path']}`.", f"- Baselines: {origin}."]
    if baselines["unavailable"]:
        lines.append(
            "- Not paired: "
            + ", ".join(f"{m} ({why})" for m, why in baselines["unavailable"].items())
            + ". Her statuses are from Model_Method_Matrix.csv."
        )
    if ours["revision_checked"]:
        lines.append(f"- Revision {ours['revision']} on both sides.")
    else:
        lines.append(
            f"- Revision not checked: no run manifest behind our rows; hers is"
            f" {baselines['revision']}."
        )
    lines.append(
        "- Served: "
        + served("ours", ours["serving"], "not recorded beside these rows")
        + "; "
        + served(
            "baselines",
            baselines["serving"],
            "in historical runs (each record's source), not recorded here",
        )
        + "."
    )
    return "\n".join(lines)


def write(result, out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "pairs.json").open("w") as f:
        json.dump(result, f, indent=1)
        f.write("\n")
    with (out / "pairs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result["cells"][0]))
        writer.writeheader()
        writer.writerows(result["cells"])
    (out / "pairs.md").write_text(table(result) + "\n")


def check_out(out, ours):
    """Refuse an output folder whose pairs.json pairs another file than `ours`."""
    path = out / "pairs.json"
    if path.exists():
        before = json.loads(path.read_text())["ours"]["path"]
        if Path(before).resolve() != Path(ours).resolve():
            raise rpb.Refuse(f"{path} pairs {before}; give another --out for {ours}")


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("backbone", help=f"her key: {', '.join(SOURCES)}")
    p.add_argument(
        "--ours", help="default: analysis/pipeline-BACKBONE/per_question.csv"
    )
    p.add_argument("--out", help="default: analysis/pairs/BACKBONE")
    args = p.parse_args(argv)
    analysis = rpb.BASE / "analysis"
    ours = args.ours or analysis / f"pipeline-{args.backbone}/per_question.csv"
    out = Path(args.out) if args.out else analysis / "pairs" / args.backbone
    try:
        check_out(out, ours)
        result = build(args.backbone, ours, rpb.XIAOYI, rpb.SUPPLEMENT)
    except (rpb.Refuse, ValueError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    write(result, out)
    print(table(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
