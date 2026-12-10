#!/usr/bin/env python3
"""The paired tests and counts that the final report quotes about the four saved
Qwen2.5-72B-Instruct-AWQ RAMDocs runs (Section sec:pipeline72 and Appendix
app:pipeline72), each printed beside the report's value.

Every question is scored as analysis/rescore_table1_v2.py scores it (the supplement's
parser, answer_boundary_v2 scorer and labels, through that script), and the runs are
paired question by question with the exact two-sided McNemar test of
backbones/reports/compare_runs.py, with Holm's correction over the four pipeline
comparisons. The pipeline is the documents-only forced run. The counts by
misinformation and by the first document's type need the documents' type labels, which
only RAMDocs itself holds (benchmarks/RAMDocs/RAMDocs_test.jsonl; analysis/README.md
says how to download it); without it they are skipped. No model calls, standard
library only.

    python3 analysis/ramdocs_72b_tests.py [--check]

--check exits 1 when a value differs from the report's.
"""

import argparse
import json
import sys
from collections import Counter

import rescore_table1_v2 as t1

sys.path.insert(0, str(t1.ROOT / "backbones/reports"))
from compare_runs import mcnemar  # noqa: E402
from report_check import Report  # noqa: E402

RAMDOCS = t1.ROOT / "benchmarks/RAMDocs/RAMDocs_test.jsonl"
PLAIN, MADAM, PIPELINE, MEMORY = t1.RUNS  # Table 1's rows, in its order
# Where the final report states a value: Section 6.1, Appendix L or both
BODY, APPENDIX = "sec:pipeline72", "app:pipeline72"
BOTH = f"{BODY} and {APPENDIX}"
QUOTED_PAIRS = {  # (score, other run): (right only for the pipeline / the other, p)
    ("answer_match", MADAM): ("108 / 53", "1.7e-05"),
    ("answer_match", PLAIN): ("112 / 48", "4.5e-07"),
    ("strict_set", MADAM): ("81 / 54", "0.025"),
    ("strict_set", PLAIN): ("82 / 53", "0.016"),
}
# Answers per parsed output, as the report quotes them
ANSWERS = {PLAIN: "1.84", MADAM: "1.67"}


def holm(ps):
    """Holm's step-down adjusted p values, in the order given."""
    order = sorted(range(len(ps)), key=ps.__getitem__)
    adjusted, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adjusted[i] = running
    return adjusted


def score_runs():
    """Each run's saved answers and per-question scores, by RAMDocs position."""
    labels, inputs, ids = t1.questions()
    runs, scored = {}, {}
    for name, file in t1.RUNS.items():
        runs[name] = t1.load_run(file, inputs, ids)
        scored[name] = []
        for i, q in enumerate(ids):
            found, status = t1.parse(runs[name][i]["output"])
            groups, wrong = labels[q]["groups"], labels[q]["wrong_groups"]
            row = t1.score(found, status, groups, wrong)
            # the scorer's own coverage test: every gold group found, wrong ones aside
            row["covered"] = t1.score(found, "answered", groups, [])["answer_match"]
            row["answers"] = len(found)
            scored[name].append(row)
    return runs, scored


def paired_tests(scored, report):
    print("Paired tests: exact two-sided McNemar, the pipeline against each baseline")
    tests = {}
    for key, other in QUOTED_PAIRS:
        pairs = list(zip(scored[PIPELINE], scored[other]))
        only_ours = sum(a[key] and not b[key] for a, b in pairs)
        only_theirs = sum(b[key] and not a[key] for a, b in pairs)
        tests[key, other] = (only_ours, only_theirs, mcnemar(only_ours, only_theirs))
    adjusted = dict(zip(tests, holm([p for _, _, p in tests.values()])))
    for (key, other), (b, c, p) in tests.items():
        split, quoted_p = QUOTED_PAIRS[key, other]
        what = key.replace("_", " ")
        # Section 6.1 quotes the answer-match tests, Appendix L the strict-set ones
        where = BODY if key == "answer_match" else APPENDIX
        label = f"{what}, right only for the pipeline / only for {other}"
        report.value(label, f"{b} / {c}", split, where)
        label = f"{what}, pipeline vs {other}, exact McNemar p"
        report.value(label, f"{p:.2g}", quoted_p, where)
        if key == "strict_set":
            label = f"{what}, pipeline vs {other}, Holm-adjusted over the four tests"
            report.value(label, f"{adjusted[key, other]:.2g}", "0.031", BOTH)
    strict = [sum(r["strict_set"] for r in scored[n]) for n in (PIPELINE, MADAM, PLAIN)]
    label = "strict set match %, pipeline / MADAM-RAG / Plain RAG"
    ours = " / ".join(f"{100 * k / len(scored[PIPELINE]):.1f}" for k in strict)
    report.value(label, ours, "28.6 / 23.2 / 22.8", BOTH)


def wrong_questions(scored, report):
    print("The pipeline's questions without answer match")
    missed = [r for r in scored[PIPELINE] if not r["answer_match"]]
    report.value("questions without answer match", str(len(missed)), "306", APPENDIX)
    miss = sum(not r["covered"] for r in missed)
    report.value("of those, missing a gold answer", str(miss), "189", APPENDIX)
    wrong = sum(r["labeled_wrong"] for r in missed)
    report.value("of those, listing a labeled wrong answer", str(wrong), "173", BOTH)


def memory(runs, report):
    print("--memory: the forced run with and without the model's own knowledge")
    differ = sum(
        runs[PIPELINE][i]["output"] != runs[MEMORY][i]["output"] for i in runs[PIPELINE]
    )
    report.value("outputs that differ between the two runs", str(differ), "1", APPENDIX)
    adjudicated = [
        x for a in runs[MEMORY].values() for x in a["trace"].get("adjudicate", [])
    ]
    tried = [
        x
        for x in adjudicated
        if any(t.get("evidence") == "memory" for t in x.get("tried", []))
    ]
    label = "adjudications in which the memory tier was tried"
    report.value(label, str(len(tried)), "45", APPENDIX)
    # src/pipeline.py adjudicate(): the tier settles only when the memory backs
    # exactly one answer, and records the basis "the model's memory"
    settled = sum(x.get("basis") == "the model's memory" for x in adjudicated)
    label = "adjudications the memory tier settled"
    report.value(label, str(settled), "0", APPENDIX)


def answers_per_parsed_output(scored, report):
    print("Answers per parsed output: outputs whose answer list the parser reads")
    for name, quoted in ANSWERS.items():
        parsed = [r["answers"] for r in scored[name] if not r["failed"]]
        label = f"{name}, over {len(parsed)} parsed outputs"
        report.value(label, f"{sum(parsed) / len(parsed):.2f}", quoted, APPENDIX)


def by_document_type(runs, scored, report):
    print("By the documents' type labels, which only RAMDocs itself holds")
    quoted = [
        ("questions without / with a misinformation document", "257 / 243"),
        ("answer match without one, pipeline / MADAM-RAG / Plain RAG", "124 / 79 / 81"),
        ("answer match with one, pipeline / MADAM-RAG / Plain RAG", "70 / 60 / 49"),
        ("first document correct / distractor / misinformation", "476 / 24 / 0"),
    ]
    if not RAMDOCS.exists():
        for label, value in quoted:
            report.skip(
                label, value, APPENDIX, "RAMDocs not downloaded (analysis/README.md)"
            )
        return
    rows = [json.loads(x) for x in RAMDOCS.read_text(encoding="utf-8").splitlines()]
    if [r["question"] for r in rows] != [
        runs[PIPELINE][i]["question"] for i in range(len(rows))
    ]:
        sys.exit(f"{RAMDOCS}: not the RAMDocs questions of the saved runs, in order")
    misinfo = [any(d["type"] == "misinfo" for d in r["documents"]) for r in rows]
    ours = [f"{misinfo.count(False)} / {misinfo.count(True)}"]
    for has in (False, True):
        counts = [
            sum(r["answer_match"] for r, m in zip(scored[n], misinfo) if m == has)
            for n in (PIPELINE, MADAM, PLAIN)
        ]
        ours.append(" / ".join(map(str, counts)))
    first = Counter(r["documents"][0]["type"] for r in rows)
    ours.append(f"{first['correct']} / {first['noise']} / {first['misinfo']}")
    for (label, value), mine in zip(quoted, ours):
        report.value(label, mine, value, APPENDIX)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="exit 1 on a mismatch")
    args = parser.parse_args(argv)
    runs, scored = score_runs()
    print(f"RAMDocs, {len(scored[PIPELINE])} questions, Qwen2.5-72B-Instruct-AWQ")
    report = Report()
    paired_tests(scored, report)
    wrong_questions(scored, report)
    memory(runs, report)
    answers_per_parsed_output(scored, report)
    by_document_type(runs, scored, report)
    return report.close(args.check)


if __name__ == "__main__":
    sys.exit(main())
