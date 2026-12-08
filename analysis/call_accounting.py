#!/usr/bin/env python3
"""The call accounting of the final report's appendix (section sec:formal, after
Proposition prop:cost), each value printed beside the report's: the 72B pipeline's
calls per question step by step, and how MADAM-RAG's calls split into debate rounds and
aggregation. As a consistency check of the trace against the call log, with no value
of the report beside it, the proposition's count must also equal the recorded calls on
every question; the script stops otherwise.

Inputs, read-only, all in this repository:
  runs/ramdocs-pipeline-forced-vllm.jsonl  the pipeline's saved forced run without
                                           memory; trace.calls names each call's step
  runs/ramdocs-madam-vllm.jsonl            MADAM-RAG's saved run, with its debate rounds
  the supplement's data/inputs.json        each RAMDocs question's documents (m)

The runs are loaded as analysis/rescore_table1_v2.py loads them. No model calls,
standard library only.

    python3 analysis/call_accounting.py [--check]

--check exits 1 when a value differs from the report's.
"""

import argparse
import sys
from collections import Counter

import rescore_table1_v2 as t1

sys.path.insert(0, str(t1.ROOT / "backbones/reports"))
from report_check import Report  # noqa: E402

PIPELINE = "ramdocs-pipeline-forced-vllm.jsonl"
MADAM = "ramdocs-madam-vllm.jsonl"
WHERE = "sec:formal"
# The proposition's terms: recall, intake, extract (m), map, explain (g), relation
# label (p) and the adjudication tiers that call (source information, other facts,
# the forced choice).
TIERS = ("sources", "facts", "choose")
STEPS = ("recall", "intake", "extract", "map", "explain", "label", *TIERS)


def every(found, n, claim):
    """`claim` when it holds on all n questions, else on how many it holds."""
    return claim if found == n else f"{claim} on {found} of {n} questions"


def pipeline(inputs, ids, report):
    print("The pipeline, forced, without memory")
    run = t1.load_run(PIPELINE, inputs, ids)
    n = len(ids)
    steps, per_doc, map_rule, proposition = Counter(), 0, 0, 0
    for i, q in enumerate(ids):
        a, m = run[i], len(inputs[q]["documents"])
        calls = Counter(x["step"] for x in a["trace"]["calls"])
        if sum(calls.values()) != a["calls"] or set(calls) - set(STEPS):
            sys.exit(
                f"{PIPELINE}: question {i}: trace.calls is not its {a['calls']} calls"
            )
        steps.update(calls)
        verified = sum(len(e["cards"]) for e in a["trace"]["extract"])
        groups = len(a["trace"].get("explain", []))
        pairs = sum(lb.get("by") == "classifier" for lb in a["trace"].get("label", []))
        tiers = sum(calls[t] for t in TIERS)
        counted = calls["recall"] + 1 + m + (verified > 1) + groups + pairs + tiers
        per_doc += calls["extract"] == m
        map_rule += calls["map"] == (verified > 1)
        proposition += (
            counted == a["calls"]
            and calls["intake"] == 1
            and calls["explain"] == groups
            and calls["label"] == pairs
        )
    mean = {s: steps[s] / n for s in STEPS}
    total = sum(mean.values())
    adjudication = sum(mean[t] for t in TIERS)
    clusters = mean["explain"] + mean["label"] + adjudication
    cards = mean["map"] + clusters
    m = [len(inputs[q]["documents"]) for q in ids]
    values = [
        ("calls per question", f"{total:.2f}", "8.38"),
        (
            "intake / extraction / map calls per question",
            f"{mean['intake']:.2f} / {mean['extract']:.2f} / {mean['map']:.2f}",
            "1.00 / 5.53 / 0.93",
        ),
        (
            "explain / relation-label / adjudication calls per question",
            f"{mean['explain']:.2f} / {mean['label']:.2f} / {adjudication:.2f}",
            "0.25 / 0.43 / 0.24",
        ),
        ("calls that depend on the extracted cards", f"{cards:.2f}", "1.85"),
        (
            "calls only with more than one answer cluster in the map, and their share",
            f"{clusters:.2f} ({100 * clusters / total:.0f}%)",
            "0.92 (11%)",
        ),
        (
            "recall / source-information calls",
            f"{steps['recall']} / {steps['sources']}",
            "0 / 0",
        ),
        (
            "documents per question m, fewest to most",
            f"{min(m)} to {max(m)}",
            "1 to 12",
        ),
        ("extraction calls", every(per_doc, n, "one per document"), "one per document"),
        (
            "map calls",
            every(map_rule, n, "whenever more than one card is verified"),
            "whenever more than one card is verified",
        ),
    ]
    for label, ours, quoted in values:
        report.value(label, ours, quoted, WHERE)
    if proposition != n:
        sys.exit(
            f"{PIPELINE}: Proposition prop:cost's count differs from the recorded calls"
            f" on {n - proposition} of {n} questions"
        )
    print(
        "  consistency check of the trace against the call log: Proposition"
        " prop:cost's count equals the recorded calls on every question"
    )


def madam(inputs, ids, report):
    print("MADAM-RAG")
    run = t1.load_run(MADAM, inputs, ids)
    n = len(ids)
    calls, rounds, aggregation, agents = [], set(), set(), 0
    for i, q in enumerate(ids):
        a, m = run[i], len(inputs[q]["documents"])
        debate = [v for k, v in a["debate"].items() if k.startswith("round")]
        calls.append(a["calls"])
        rounds.add(len(debate))
        aggregation.add(a["calls"] - m * len(debate))
        agents += all(len(r["answers"]) == m for r in debate)
    values = [
        ("calls per question", f"{sum(calls) / n:.1f}", "18.2"),
        ("fewest to most calls", f"{min(calls)} to {max(calls)}", "3 to 39"),
        ("debate rounds per question", " or ".join(map(str, sorted(rounds))), "2 or 3"),
        ("agents per round", every(agents, n, "one per document"), "one per document"),
        (
            "aggregation calls per question (calls minus m per round)",
            f"{min(aggregation)} to {max(aggregation)}",
            "1 to 3",
        ),
    ]
    for label, ours, quoted in values:
        report.value(label, ours, quoted, WHERE)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="exit 1 on a mismatch")
    args = parser.parse_args(argv)
    _, inputs, ids = t1.questions()
    print(f"RAMDocs, {len(ids)} questions, Qwen2.5-72B-Instruct-AWQ")
    report = Report()
    pipeline(inputs, ids, report)
    madam(inputs, ids, report)
    return report.close(args.check)


if __name__ == "__main__":
    sys.exit(main())
