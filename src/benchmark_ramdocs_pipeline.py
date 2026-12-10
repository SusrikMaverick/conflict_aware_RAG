"""RAMDocs: our pipeline (src/pipeline.py).

Each question's documents go to the pipeline as texts only, because a RAMDocs document's
other fields are its gold labels. The answers of the pipeline's entries become the
"All Correct Answers" list that the scorer reads.

`--mode` says what the pipeline does with a contradiction that nothing settles:
- forced (the default here): it picks the better-supported answer. RAMDocs wants one list
  of answers, so this is the score to compare with MADAM-RAG's.
- disagree: it reports both sides and lists neither, so RAMDocs counts the question as
  wrong. What matters then is how often the pipeline is right when it does answer.

`--memory` lets the model's own knowledge break ties, as a last resort. Off by default.
`--near-copy-entity-check` checks isolated cross-entity near-copies before relation labeling.
`--verify-entities` keeps two entities apart only if a quoted detail other than the
disputed answer tells them apart (`pipeline.verify_entity_splits`).
`--ablate STEP` switches one step off (repeatable), to measure what it adds: verify, map,
explain, labels or adjudicate (see `pipeline.ABLATIONS`). Ablations are run on the dev set.

`--check N` is a smoke test before a full run: N questions with the run's settings, and a
report on whether the model's replies could be read. It prints no answers and no score,
and writes nothing to the run files.

    python -m src.benchmark_ramdocs_pipeline [--mode disagree] [--memory] [--verify-entities] [--shuffle] [--data dev] [--backend hf]
    python -m src.benchmark_ramdocs_pipeline --check 10 [--memory]
"""
import argparse
import collections
import functools
import hashlib
import json
import statistics
import time
import traceback
from pathlib import Path

from src import pipeline, ramdocs


def answer(llm, row, mode, memory, near_copy_entity_check=False, ablate=(), verify_entities=False):
    # The texts, never the gold labels; and where a benchmark has them, the source and date.
    documents = [{"text": d["text"], **{k: d[k] for k in ("source", "date") if k in d}} for d in row["documents"]]
    result = pipeline.run(llm, row["question"], documents, mode, memory, near_copy_entity_check=near_copy_entity_check,
                          verify_entities=verify_entities, ablate=ablate)
    listed = [a for e in result["entries"] for a in e["answers"]]
    output = f"All Correct Answers: {json.dumps(listed, ensure_ascii=False)}. Explanation: {result['response']}"
    cost = {k: result[k] for k in ("calls", "prompt_tokens", "completion_tokens", "capped")}
    return {"output": output, **cost, "status": result["status"], "entries": result["entries"],
            "trace": result["trace"]}


def report(rows, answers):
    """Beyond the score: how the questions ended, and how the settled ones scored."""
    if any("entity_verification" in result["trace"] for result in answers.values()):
        checks = [r for result in answers.values() for r in result["trace"].get("entity_verification", [])]
        joined = sum("joined_as" in r for r in checks)
        print(f"Entity verification: {len(checks)} entity pairs checked, {joined} joined into one entity, "
              f"in {sum(any('joined_as' in r for r in a['trace'].get('entity_verification', [])) for a in answers.values())} questions")
    if "gold_answers" not in rows[0]:  # AmbigDocs or CONFLICTS: its own score, printed by ramdocs.main
        statuses = collections.Counter(a["status"] for a in answers.values())
        print("Status: " + ", ".join(f"{status} {n}" for status, n in statuses.most_common()))
        return
    def correct(ids):
        right = sum(ramdocs.score(answers[i]["output"], rows[i]["gold_answers"], rows[i]["wrong_answers"])
                    for i in ids)
        return f"{len(ids)} questions, {right} correct" + (f" = {100 * right / len(ids):.1f}" if ids else "")

    statuses = collections.Counter(a["status"] for a in answers.values())
    forced = [i for i, a in answers.items() if any(e["basis"].startswith("forced") for e in a["entries"])]
    settled = [i for i, a in answers.items() if a["status"] == "answered" and i not in forced]
    print("Status: " + ", ".join(f"{status} {n}" for status, n in statuses.most_common()))
    print(f'Settled by evidence (no forced pick, no "sources disagree"): {correct(settled)}')
    if forced:
        print(f"With a forced pick: {correct(forced)}")

    exact, wrong, covered = 0, 0, 0
    for i, result in answers.items():
        predicted = {ramdocs.normalize(a) for e in result["entries"] for a in e["answers"]} - {""}
        gold = {ramdocs.normalize(a) for a in rows[i]["gold_answers"]} - {""}
        wrong_only = {ramdocs.normalize(a) for a in rows[i]["wrong_answers"]} - gold - {""}
        remaining = " | ".join(sorted(predicted))
        for label in sorted(gold, key=lambda label: (-len(label), label)):
            remaining = ramdocs.words(label).sub("|", remaining)
        exact += predicted == gold
        wrong += any(ramdocs.words(label).search(remaining) for label in wrong_only)
        covered += bool(predicted)
    n = len(rows)
    print(f"Strict exact answer set: {exact}/{n}; any labeled wrong answer: {wrong}/{n}; "
          f"answer coverage: {covered}/{n}")
    audits = [trial for result in answers.values() for trial in result["trace"].get("entity_check", [])]
    if any("entity_check" in result["trace"] for result in answers.values()):
        aligned = sum("aligned" in trial for trial in audits)
        print(f"Near-copy pairs flagged: {len(audits)}; pairs aligned: {aligned}")


def check(args, method):
    """The smoke test. Questions spread over the benchmark, the same server and settings as
    a run, asked one at a time; then one question asked again, which must give the same
    record back (alone, with no batch around it, decoding is deterministic)."""
    rows, _ = ramdocs.load(args.data)
    if args.shuffle:
        rows = ramdocs.shuffled(rows)
    ids = list(range(0, len(rows), max(1, len(rows) // args.check)))[:args.check]
    data = "" if args.data == "ramdocs" else f"{args.data}-"
    name = f"check-{data}pipeline-{run_name(args)}{'-shuffled' * args.shuffle}-{args.backend}.jsonl"
    path = ramdocs.ROOT / "runs" / name  # for finding faults, kept apart from the run files
    path.parent.mkdir(exist_ok=True)
    print(f"Smoke test: {len(ids)} questions ({ramdocs.DATASETS[args.data]}), mode {args.mode}, memory {'on' if args.memory else 'off'}, "
          f"near-copy entity check {'on' if args.near_copy_entity_check else 'off'}, "
          f"entity verification {'on' if args.verify_entities else 'off'}, "
          f"documents {'shuffled' if args.shuffle else 'in RAMDocs order'}, "
          f"backend {args.backend}.", flush=True)
    records, errors, seconds, same = [], [], [], None
    with ramdocs.LLM(args.backend, serve_args=ramdocs.SERVE_ARGS) as llm, open(path, "w", encoding="utf-8") as f:
        for n, i in enumerate(ids, 1):
            start = time.time()
            try:
                record = ramdocs.ask(llm, rows, i, method)
            except Exception:
                errors.append(i)
                print(f"[{n}/{len(ids)}] question {i}: ERROR\n{traceback.format_exc()}", flush=True)
                continue
            seconds.append(time.time() - start)
            records.append(record)
            f.write(json.dumps(record) + "\n")
            f.flush()
            print(f"[{n}/{len(ids)}] question {i}: {len(rows[i]['documents'])} documents, {record['calls']} calls, "
                  f"{seconds[-1]:.0f} s", flush=True)
        if records:
            print(f"Asking question {records[0]['id']} again ...", flush=True)
            try:
                same = ramdocs.ask(llm, rows, records[0]["id"], method) == records[0]
            except Exception:
                print(traceback.format_exc(), flush=True)
                same = False

    calls = [c for r in records for c in r["trace"]["calls"]]
    steps = collections.defaultdict(collections.Counter)
    for c in calls:
        steps[c["step"]].update(calls=1, capped=c["capped"], unreadable=not c["json"])
    extract = [e for r in records for e in r["trace"]["extract"]]
    kept = sum(len(e["cards"]) for e in extract)
    dropped = sum(len(e["dropped"]) for e in extract)
    unread = sum("unread" in e for e in extract)
    close = sum(c["quote"] == "close" for e in extract for c in e["cards"])
    by_text = sum(r["trace"]["map"]["grouped_by"] == "text match" for r in records)
    no_choice = sum(e["basis"].startswith("forced: nothing favors") for r in records for e in r["entries"])
    total = collections.Counter()
    for counts in steps.values():
        total.update(counts)

    print("\nModel calls by step: calls, hit the token cap, reply had no readable JSON")
    for step, counts in steps.items():
        print(f"  {step:8} {counts['calls']:4} {counts['capped']:4} {counts['unreadable']:4}")
    print(f"  {'all':8} {total['calls']:4} {total['capped']:4} {total['unreadable']:4}")
    print(f"Documents whose cards could not be read at all: {unread} of {len(extract)}")
    print(f"Cards kept: {kept} ({close} with a nearly exact quote); dropped because the quote is not in "
          f"the document: {dropped}")
    print(f"Questions where the model's grouping could not be read (grouped by text instead): {by_text} "
          f"of {len(records)}")
    print(f"Forced picks where the model's choice could not be read: {no_choice}")
    print(f"Question asked twice, same record both times: {'yes' if same else 'NO'}")
    if seconds:
        mean = statistics.mean(seconds)
        print(f"Time: {mean:.0f} s per question one at a time, so about {mean * len(rows) / 3600:.1f} h for all "
              f"{len(rows)}; a run asks {ramdocs.WORKERS} at once, roughly 3-4 times faster (plus model startup)")
    print(f"Records, for finding faults: {path}")

    problems = [
        f"{len(errors)} questions failed with an error" if errors else "",
        "the repeated question came back different, though asked alone" if not same else "",
        "over 3% of replies had no readable JSON" if total["unreadable"] > 0.03 * total["calls"] else "",
        "over 3% of calls hit their token cap" if total["capped"] > 0.03 * total["calls"] else "",
        "over 15% of cards were dropped" if dropped > 0.15 * max(1, kept + dropped) else "",
        "the model's grouping could not be read in over 10% of questions" if by_text > 0.1 * len(records) else "",
    ]
    problems = [p for p in problems if p]
    if problems:
        print("\nFAIL: " + "; ".join(problems) + ". Resolve these before a full run.")
    else:
        print("\nPASS: ready for a full run.")


def run_name(args):
    """The run's name. `ramdocs.main` adds "-shuffled" to it for --shuffle."""
    return (args.mode + "-memory" * args.memory + "-near-copy-entity" * args.near_copy_entity_check
            + "-verify-entities" * args.verify_entities + "".join(f"-no-{step}" for step in sorted(set(args.ablate))))


def method(mode="forced", memory=False, near_copy_entity_check=False, verify_entities=False, ablate=()):
    """A configuration of the pipeline, as `ramdocs.main` takes it: the run's name, its
    title, the answer function and the fingerprint that the run file records."""
    ablate = tuple(sorted(set(ablate)))
    args = argparse.Namespace(mode=mode, memory=memory, near_copy_entity_check=near_copy_entity_check,
                              verify_entities=verify_entities, ablate=ablate)
    code = Path(pipeline.__file__).read_bytes() + Path(__file__).read_bytes()
    title = (f"our pipeline, {mode}" + ", with memory" * memory
             + ", with near-copy entity check" * near_copy_entity_check
             + ", with entity verification" * verify_entities + "".join(f", without {step}" for step in ablate))
    fingerprint = {"code_sha256": hashlib.sha256(code).hexdigest(), "mode": mode, "memory": memory,
                   "near_copy_entity_check": near_copy_entity_check,
                   **({"verify_entities": True} if verify_entities else {}),
                   **({"ablate": list(ablate)} if ablate else {}),
                   "decoding": pipeline.DECODING}  # each step's token cap is in the code
    return (f"pipeline-{run_name(args)}", title,
            functools.partial(answer, mode=mode, memory=memory, near_copy_entity_check=near_copy_entity_check,
                              ablate=ablate, verify_entities=verify_entities), fingerprint)


if __name__ == "__main__":
    parser = ramdocs.parser("our pipeline")
    parser.add_argument("--mode", choices=pipeline.MODES, default="forced",
                        help='for a contradiction nothing settles: "forced" picks the better-supported answer '
                             '(default, the score to compare), "disagree" reports both sides')
    parser.add_argument("--memory", action="store_true",
                        help="let the model's own knowledge break ties, as a last resort")
    parser.add_argument("--near-copy-entity-check", action="store_true",
                        help="check cross-entity pairs backed by nearly identical documents")
    parser.add_argument("--verify-entities", action="store_true",
                        help="keep two entities apart only if a quoted detail other than the answer tells them apart")
    parser.add_argument("--ablate", action="append", choices=list(pipeline.ABLATIONS), default=[],
                        help="switch a step off, to measure what it adds (repeatable); run these on the "
                             "dev set: " + "; ".join(f"{k}: {v}" for k, v in pipeline.ABLATIONS.items()))
    parser.add_argument("--check", type=int, metavar="N",
                        help="smoke test before a full run: N questions, a report on whether the replies could "
                             "be read; no answers, no score, nothing written to the run files")
    args = parser.parse_args()
    name, title, answer_one, fingerprint = method(args.mode, args.memory, args.near_copy_entity_check,
                                                  args.verify_entities, args.ablate)
    if args.check:
        check(args, answer_one)
    else:
        rows, answers = ramdocs.main(name, title, answer_one, fingerprint, args.backend, args.shuffle, args.data)
        report(rows, answers)
