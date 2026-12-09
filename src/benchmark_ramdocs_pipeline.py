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
`--experiment` enables one of the independent Evidence-Map follow-ups.
`--document-notes-run` lets subject-first reuse the verified notes from a completed run.

`--check N` is a quick test before a full run: N questions with the run's settings, and a
report on whether the model's replies could be read. It prints no answers and no score,
and writes nothing to the run files.

    python -m src.benchmark_ramdocs_pipeline [--mode disagree] [--memory] [--backend hf]
    python -m src.benchmark_ramdocs_pipeline --check 10 [--memory]
"""
import collections
import functools
import hashlib
import json
import statistics
import time
import traceback
from pathlib import Path

from src import pipeline, ramdocs


def answer(llm, row, mode, memory, near_copy_entity_check=False, experiment=None, notes_cache=None):
    documents = [{"text": d["text"]} for d in row["documents"]]  # the texts, never the gold labels
    cached_notes = None
    if notes_cache is not None:
        from src.subject_notes_cache import input_key

        cached_notes = notes_cache.get(input_key(row))
    result = pipeline.run(llm, row["question"], documents, mode, memory,
                          near_copy_entity_check=near_copy_entity_check, experiment=experiment,
                          cached_document_notes=cached_notes)
    listed = [a for e in result["entries"] for a in e["answers"]]
    output = f"All Correct Answers: {json.dumps(listed, ensure_ascii=False)}. Explanation: {result['response']}"
    cost = {k: result[k] for k in ("calls", "prompt_tokens", "completion_tokens", "capped")}
    return {"output": output, **cost, "status": result["status"], "entries": result["entries"],
            "trace": result["trace"]}


def report(rows, answers, *, experiment=None):
    """Beyond the score: how the questions ended, and how the settled ones scored."""
    def correct(ids):
        right = sum(ramdocs.score(answers[i]["output"], rows[i]["gold_answers"], rows[i]["wrong_answers"])
                    for i in ids)
        return f"{len(ids)} questions, {right} correct" + (f" = {100 * right / len(ids):.1f}" if ids else "")

    statuses = collections.Counter(a["status"] for a in answers.values())
    print("Status: " + ", ".join(f"{status} {n}" for status, n in statuses.most_common()))
    if any("combined_review" in a["trace"] for a in answers.values()):
        forced = [i for i, a in answers.items()
                  if any(e["basis"].startswith("forced") for e in a["trace"]["combined_review"]["draft"])]
        print(f"Final score where the Evidence-Map draft made a forced pick: {correct(forced)}")
    else:
        forced = [i for i, a in answers.items() if any(e["basis"].startswith("forced") for e in a["entries"])]
        settled = [i for i, a in answers.items() if a["status"] == "answered" and i not in forced]
        print(f'Settled by evidence (no forced pick, no "sources disagree"): {correct(settled)}')
        if forced:
            print(f"With a forced pick: {correct(forced)}")

    exact, wrong, covered, card_coverage = 0, 0, 0, 0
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
        if experiment == "subject-first":
            card_values = {ramdocs.normalize(card["answer"])
                           for document in result["trace"]["extract"] for card in document["cards"]}
            card_coverage += gold <= card_values
    n = len(rows)
    print(f"Strict exact answer set: {exact}/{n}; any labeled wrong answer: {wrong}/{n}; "
          f"answer coverage: {covered}/{n}")
    if experiment == "subject-first":
        print(f"Every expected answer present in extracted cards: {card_coverage}/{n}")
        traces = [result["trace"]["subject_first"] for result in answers.values()]
        reused = sum(trace["notes_source"] == "saved" for trace in traces)
        guided = sum(len(trace["guided_documents"]) for trace in traces)
        print(f"Questions with reused document notes: {reused}/{n}; "
              f"document extractions guided by notes: {guided}")
    audits = [trial for result in answers.values() for trial in result["trace"].get("entity_check", [])]
    if any("entity_check" in result["trace"] for result in answers.values()):
        aligned = sum("aligned" in trial for trial in audits)
        print(f"Near-copy pairs flagged: {len(audits)}; pairs aligned: {aligned}")
    steps = collections.Counter(call["step"] for result in answers.values() for call in result["trace"]["calls"])
    additional = [f"{step}: {count}" for step, count in steps.items()
                  if step in ("combined_recall", "combined_review", "document_notes",
                              "missing_answers", "verify_missing_answers", "opposing_evidence",
                              "subject_first_extract")]
    if additional:
        print("Follow-up calls: " + ", ".join(additional))
    reviews = collections.Counter(result["trace"]["combined_review"]["decision"]
                                  for result in answers.values() if "combined_review" in result["trace"])
    if reviews:
        print("Combined review decisions: " + "; ".join(f"{decision}: {count}" for decision, count in reviews.items()))
    notes = [result["trace"]["document_notes"]["documents_with_notes"]
             for result in answers.values() if "document_notes" in result["trace"]]
    if notes:
        print(f"Verified document notes: {sum(notes)} documents across {sum(bool(n) for n in notes)} questions")
    recovered = [len(result["trace"]["missing_answers"]["accepted"])
                 for result in answers.values() if "missing_answers" in result["trace"]]
    if recovered:
        print(f"Answers added by the recovery pass: {sum(recovered)} across {sum(bool(n) for n in recovered)} questions")
    opposing_checks = [trial["opposing_evidence_check"] for result in answers.values()
                       for decision in result["trace"]["adjudicate"] for trial in decision["tried"]
                       if "opposing_evidence_check" in trial]
    if opposing_checks or experiment == "opposing-evidence":
        accepted = sum(check["accepted"] for check in opposing_checks)
        print(f"Opposing passages reviewed: {len(opposing_checks)}; accepted: {accepted}; "
              f"rejected: {len(opposing_checks) - accepted}")


def check(args, method):
    """The quick test. Questions spread over the benchmark, the same server and settings as
    a run, then one question asked again: a resumed run needs the same record back."""
    rows, _ = ramdocs.load()
    ids = list(range(0, len(rows), max(1, len(rows) // args.check)))[:args.check]
    name = f"check-pipeline-{run_name(args)}-{args.backend}.jsonl"
    path = ramdocs.ROOT / "runs" / name  # for finding faults, kept apart from the run files
    path.parent.mkdir(exist_ok=True)
    print(f"Quick test: {len(ids)} RAMDocs questions, mode {args.mode}, memory {'on' if args.memory else 'off'}, "
          f"near-copy entity check {'on' if args.near_copy_entity_check else 'off'}, "
          f"experiment {args.experiment or 'off'}, "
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
        print(f"Time: {mean:.0f} s per question, so about {mean * len(rows) / 3600:.1f} h for all {len(rows)} "
              f"(plus model startup)")
    print(f"Records, for finding faults: {path}")

    problems = [
        f"{len(errors)} questions failed with an error" if errors else "",
        "the repeated question came back different, so an interrupted run could not resume" if not same else "",
        "over 3% of replies had no readable JSON" if total["unreadable"] > 0.03 * total["calls"] else "",
        "over 3% of calls hit their token cap" if total["capped"] > 0.03 * total["calls"] else "",
        "over 15% of cards were dropped" if dropped > 0.15 * max(1, kept + dropped) else "",
        "the model's grouping could not be read in over 10% of questions" if by_text > 0.1 * len(records) else "",
    ]
    problems = [p for p in problems if p]
    if problems:
        print("\nNOT READY: " + "; ".join(problems) + ". Send this output before starting the full run.")
    else:
        print("\nLOOKS FINE: start the full run.")


def run_name(args):
    name = args.mode + "-memory" * args.memory + "-near-copy-entity" * args.near_copy_entity_check
    return f"{name}-{args.experiment}" if args.experiment else name


if __name__ == "__main__":
    parser = ramdocs.parser("our pipeline")
    parser.add_argument("--mode", choices=pipeline.MODES, default="forced",
                        help='for a contradiction nothing settles: "forced" picks the better-supported answer '
                             '(default, the score to compare), "disagree" reports both sides')
    parser.add_argument("--memory", action="store_true",
                        help="let the model's own knowledge break ties, as a last resort")
    parser.add_argument("--near-copy-entity-check", action="store_true",
                        help="check cross-entity pairs backed by nearly identical documents")
    parser.add_argument("--experiment", choices=pipeline.EXPERIMENTS, help="enable one Evidence-Map follow-up")
    parser.add_argument("--document-notes-run", type=Path,
                        help="reuse notes from this completed document-notes JSONL for subject-first")
    parser.add_argument("--check", type=int, metavar="N",
                        help="quick test before a full run: N questions, a report on whether the replies could "
                             "be read; no answers, no score, nothing written to the run files")
    args = parser.parse_args()
    notes_cache, notes_sha256 = None, None
    if args.document_notes_run is not None:
        if args.experiment != "subject-first":
            parser.error("--document-notes-run requires --experiment subject-first")
        from src.subject_notes_cache import load_notes_cache

        inputs, data_sha256 = ramdocs.load()
        try:
            notes_cache, notes_sha256 = load_notes_cache(args.document_notes_run, inputs, data_sha256)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    method = functools.partial(answer, mode=args.mode, memory=args.memory,
                               near_copy_entity_check=args.near_copy_entity_check, experiment=args.experiment,
                               notes_cache=notes_cache)
    if args.check:
        check(args, method)
    else:
        code = Path(pipeline.__file__).read_bytes() + Path(__file__).read_bytes()
        if args.experiment:
            module = args.experiment.replace("-", "_")
            code += Path(pipeline.__file__).with_name(f"{module}.py").read_bytes()
        if args.experiment == "subject-first":
            for dependency in ("document_notes.py", "subject_notes_cache.py"):
                code += Path(pipeline.__file__).with_name(dependency).read_bytes()
        rows, answers = ramdocs.main(
            f"pipeline-{run_name(args)}",
            f"our pipeline, {args.mode}" + ", with memory" * args.memory
            + ", with near-copy entity check" * args.near_copy_entity_check
            + (f", experiment {args.experiment}" if args.experiment else ""),
            method,
            {"code_sha256": hashlib.sha256(code).hexdigest(), "mode": args.mode, "memory": args.memory,
             "near_copy_entity_check": args.near_copy_entity_check,
             **({"experiment": args.experiment} if args.experiment else {}),
             **({"document_notes_run_sha256": notes_sha256} if notes_sha256 else {}),
             "decoding": pipeline.DECODING},  # each step's token cap is in the code
            args.backend)
        report(rows, answers, experiment=args.experiment)
