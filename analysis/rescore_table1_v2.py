#!/usr/bin/env python3
"""Rescore the four saved Qwen2.5-72B RAMDocs runs with the supplement's
answer_boundary_v2 scorer: every column of the final report's preliminary comparison
(label tab:preliminary-results).

Each output becomes an answer list through the supplement's own parser (plain_parse,
the JSON list after "All Correct Answers:"). An output without a readable list is a
parse error, which the scorer counts as failed and never as wrong. The lists are scored
against the supplement's RAMDocs labels; a run's question i is the supplement's
ramdocs-i, which the script checks by the question text. No model calls, no download,
standard library only.

Inputs, read-only:
  runs/ramdocs-<method>-vllm.jsonl   the four runs, in this repository
  xiaoyi_2026-11-22_supplementary_code/source/deliverables/Conflict_QA_Submission_v7/
    code/                            the scorer (evaluation.py, src/metrics.py,
                                     src/legacy_evaluation.py), the parser
                                     (src/baseline_prompts.py), data/evaluation.json
                                     and data/inputs.json

    python3 analysis/rescore_table1_v2.py
"""

import json
import sys
import types
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE = (
    ROOT
    / "xiaoyi_2026-11-22_supplementary_code/source/deliverables"
    / "Conflict_QA_Submission_v7/code"
)
# The scorer imports its helpers as src.*, which must be the supplement's src/. Binding
# it first keeps this repository's own src package from shadowing it wherever the
# repository root is on sys.path (for example through PYTHONPATH). Nothing is written
# beside the supplement's sources.
sys.dont_write_bytecode = True
sys.path.insert(0, str(CORE))
sys.modules["src"] = types.ModuleType("src")
sys.modules["src"].__path__ = [str(CORE / "src")]

from evaluation import METRIC_VERSION, score  # noqa: E402

from src.baseline_prompts import plain_parse  # noqa: E402

# The table's rows and the runs behind them
RUNS = {
    "Plain RAG": "ramdocs-baseline-vllm.jsonl",
    "MADAM-RAG": "ramdocs-madam-vllm.jsonl",
    "Evidence-Map Pipeline, forced": "ramdocs-pipeline-forced-vllm.jsonl",
    "Evidence-Map Pipeline, forced, memory": "ramdocs-pipeline-forced-memory-vllm.jsonl",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def parse(output):
    """The answer list and status the scorer takes."""
    try:
        answers = plain_parse(output)
    except (ValueError, SyntaxError):
        return [], "parse_error"
    return answers, "answered" if answers else "abstain"


def questions():
    """The supplement's labels and inputs by question id, and the RAMDocs question
    ids in RAMDocs order."""
    labels = read_json(CORE / "data/evaluation.json")
    inputs = {row["question_id"]: row for row in read_json(CORE / "data/inputs.json")}
    ids = sorted(q for q, label in labels.items() if label["dataset"] == "RAMDocs")
    return labels, inputs, ids


def load_run(file, inputs, ids):
    """A saved run's answers by position (question i is the supplement's ids[i]); it
    stops unless the run holds one answer per RAMDocs question, in RAMDocs order."""
    _, *lines = (ROOT / "runs" / file).read_text(encoding="utf-8").splitlines()
    answers = {a["id"]: a for a in map(json.loads, lines)}
    if sorted(answers) != list(range(len(ids))) or any(
        answers[i]["question"] != inputs[q]["question"] for i, q in enumerate(ids)
    ):
        sys.exit(f"{file}: not one answer per RAMDocs question, in RAMDocs order")
    return answers


def main():
    labels, inputs, ids = questions()
    n = len(ids)
    print(f"RAMDocs, {n} questions, scored with {METRIC_VERSION}")
    print(
        "Method | Match % (count) | Strict % (count) | Wrong | Failed | Calls"
        " | Input tok. | Output tok."
    )
    for name, file in RUNS.items():
        answers = load_run(file, inputs, ids)
        totals = Counter()
        for i, q in enumerate(ids):
            found, status = parse(answers[i]["output"])
            groups, wrong = labels[q]["groups"], labels[q]["wrong_groups"]
            totals.update(score(found, status, groups, wrong))
        cost = {
            k: sum(a[k] for a in answers.values()) / n
            for k in ("calls", "prompt_tokens", "completion_tokens")
        }
        cells = [
            f"{100 * totals['answer_match'] / n:.1f} ({totals['answer_match']})",
            f"{100 * totals['strict_set'] / n:.1f} ({totals['strict_set']})",
            str(totals["labeled_wrong"]),
            str(totals["failed"]),
            f"{cost['calls']:.1f}",
            f"{cost['prompt_tokens']:,.0f}",
            f"{cost['completion_tokens']:,.0f}",
        ]
        print(" | ".join([name, *cells]))


if __name__ == "__main__":
    main()
