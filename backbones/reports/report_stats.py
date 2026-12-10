"""Twelve cross-backbone statistics that the report's text quotes, each printed beside
the report's value.

The final report gives eleven of them, all in Appendix app:xb. The twelfth, RobustRAG's
abstentions on EXAONE-3.5-7.8B's ConflictBank-500 questions, is in the longer form of
Section sec:xb; the final build prints the shorter form, and its Appendix app:xb gives
the questions RobustRAG answers.

From the scored files in analysis/ alone:
  Llama-3.3-70B's RAMDocs answer match, its Wilson 95% interval and a pooled
    two-proportion z-test against the RAMDocs paper's 34.40% read as 172 of 500
    (pipeline-llama33_70b_fp8/summary.csv);
  how many of Qwen3-32B-AWQ's not-significant cells (without memory, Bonferroni over its
    42 tests) have an unadjusted Wald interval that excludes zero (pairs/qwen3_32b);
  EXAONE-3.5-7.8B's Astute RAG cell on RGB and how many one-question changes move it
    across its threshold, 0.05/48 (pairs/exaone_8b).
With the baseline matrix's scored rows in the folder of the baseline runs as well
(BASELINE_TREE; analysis/external_matrix_20261124/<key>/per_question_engine.csv):
  strict set match on RAMDocs against Plain RAG on Qwen3-32B-AWQ, Qwen3.5-35B-A3B and
    EXAONE-3.5-7.8B, with the exact McNemar p the report gives;
  RobustRAG's abstentions on EXAONE-3.5-7.8B's ConflictBank-500 questions and the cell
    on the questions it answers.
Without BASELINE_TREE those values are skipped. Standard library only.

    python3 reports/report_stats.py [--check]

--check exits 1 when a value differs from the report's.
"""

import argparse
import csv
import math
import os
import sys
from pathlib import Path
from statistics import NormalDist

from compare_runs import mcnemar
from report_check import Report

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
MATRIX = Path("analysis/external_matrix_20261124")  # in her tree
# The baseline matrix's scored rows that the six values read
SCORED_ROWS = [
    MATRIX / key / "per_question_engine.csv"
    for key in ("qwen3_32b", "qwen35_35b", "exaone_8b")
]
Z95 = NormalDist().inv_cdf(0.975)
OURS = "evidence_map"  # the pipeline without memory
NEEDS_TREE = "set BASELINE_TREE to the folder of the baseline runs (README.md)"


def wilson(k, n, z=Z95):
    """The Wilson score interval of k successes in n."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def two_proportion_z(k1, k2, n):
    """The pooled two-proportion z-test of k1 of n against k2 of n, two-sided."""
    pooled = (k1 + k2) / (2 * n)
    z = (k1 - k2) / n / math.sqrt(pooled * (1 - pooled) * 2 / n)
    return z, 2 * NormalDist().cdf(-abs(z))


def wald_excludes_zero(b, c, n, z=Z95):
    """Whether the unadjusted Wald interval of a paired difference in proportions,
    (c - b) / n, excludes zero."""
    return abs(c - b) / n > z * math.sqrt(b + c - (c - b) ** 2 / n) / n


def flips(b, c, alpha):
    """The fewest one-question changes, each moving b or c by one, after which the
    exact McNemar test of the cell falls on the other side of alpha."""
    significant = mcnemar(b, c) < alpha
    for d in range(1, b + c + 2):
        for db in range(-d, d + 1):
            for dc in {d - abs(db), abs(db) - d}:
                nb, nc = b + db, c + dc
                if min(nb, nc) >= 0 and (mcnemar(nb, nc) < alpha) != significant:
                    return d
    return None


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def rows(path, method, dataset):
    """A per-question file's rows for one method and dataset, by question id."""
    return {
        r["question_id"]: r
        for r in read_csv(path)
        if (r["method"], r["dataset"]) == (method, dataset)
    }


def pairs(key):
    """A backbone's paired tests, by (pipeline variant, baseline, dataset)."""
    found = read_csv(ANALYSIS / "pairs" / key / "pairs.csv")
    return {(r["ours"], r["baseline"], r["dataset"]): r for r in found}, len(found)


def from_the_scored_files(report):
    print("From the scored files in analysis/")
    summary = read_csv(ANALYSIS / "pipeline-llama33_70b_fp8/summary.csv")
    [row] = [r for r in summary if (r["dataset"], r["method"]) == ("RAMDocs", OURS)]
    k, n = int(row["answer_match"]), int(row["n"])
    label = "Llama-3.3-70B, RAMDocs answer match"
    report.value(
        label, f"{k} of {n} ({100 * k / n:.1f}%)", "198 of 500 (39.6%)", "app:xb"
    )
    low, high = wilson(k, n)
    label = "Llama-3.3-70B, Wilson 95% interval, %"
    report.value(
        label, f"{100 * low:.1f} to {100 * high:.1f}", "35.4 to 44.0", "app:xb"
    )
    z, p = two_proportion_z(k, 172, n)
    label = "Llama-3.3-70B against the RAMDocs paper's 172 of 500, two-proportion test"
    report.value(label, f"z = {z:.2f}, p = {p:.3f}", "z = 1.70, p = 0.089", "app:xb")

    cells, tests = pairs("qwen3_32b")
    alpha = 0.05 / tests
    quiet = [r for (ours, _, _), r in cells.items() if ours == OURS]
    quiet = [r for r in quiet if float(r["mcnemar_p"]) >= alpha]
    wide = sum(
        wald_excludes_zero(int(r["baseline_only"]), int(r["ours_only"]), int(r["n"]))
        for r in quiet
    )
    label = (
        "Qwen3-32B-AWQ, not-significant cells whose unadjusted 95% Wald interval"
        " excludes zero"
    )
    report.value(label, f"{wide} of {len(quiet)}", "3 of 10", "app:xb")

    cells, tests = pairs("exaone_8b")
    cell = cells[OURS, "astute_structured1024", "RGB"]
    b, c, p = (
        int(cell["baseline_only"]),
        int(cell["ours_only"]),
        float(cell["mcnemar_p"]),
    )
    label = "EXAONE-3.5-7.8B, Astute RAG on RGB"
    ours = f"b/c = {b}/{c}, p = {p:.2g}"
    report.value(label, ours, "b/c = 32/10, p = 0.00094", "app:xb")
    label = "EXAONE-3.5-7.8B, Astute RAG on RGB: question changes to the threshold"
    report.value(label, str(flips(b, c, 0.05 / tests)), "1", "app:xb")


def from_her_tree(tree, report):
    print("With the baseline matrix's scored rows in the baseline tree (BASELINE_TREE)")
    quoted = [
        ("qwen3_32b", "Qwen3-32B-AWQ", "113 against 110, p = 0.85"),
        ("qwen35_35b", "Qwen3.5-35B-A3B", "133 against 147"),
        ("exaone_8b", "EXAONE-3.5-7.8B", "95 against 49, p = 2.2e-06"),
    ]
    robust = [
        ("EXAONE-3.5-7.8B, RobustRAG's abstentions on ConflictBank-500", "291 of 500"),
        (
            "of the questions only the pipeline gets right, RobustRAG's abstentions",
            "76 of 105",
        ),
        ("the questions RobustRAG answers, and the cell on them", "209, b/c = 47/29"),
    ]
    places = ["sec:xb", "app:xb", "app:xb"]
    if tree is None:
        for key, name, value in quoted:
            label = f"{name}, RAMDocs strict set match against Plain RAG"
            report.skip(label, value, "app:xb", NEEDS_TREE)
        for (label, value), where in zip(robust, places):
            report.skip(label, value, where, NEEDS_TREE)
        return
    for key, name, value in quoted:
        mine = rows(ANALYSIS / f"pipeline-{key}/per_question.csv", OURS, "RAMDocs")
        hers = rows(
            tree / MATRIX / key / "per_question_engine.csv", "plain_1024", "RAMDocs"
        )
        if mine.keys() != hers.keys():
            sys.exit(f"{key}: the pipeline and Plain RAG score different questions")
        strict = {
            q: (mine[q]["strict_set"] == "1", hers[q]["strict_set"] == "1")
            for q in mine
        }
        b = sum(h and not m for m, h in strict.values())
        c = sum(m and not h for m, h in strict.values())
        counts = [sum(side) for side in zip(*strict.values())]
        ours = f"{counts[0]} against {counts[1]}"
        if ", p = " in value:
            ours += f", p = {mcnemar(b, c):.2g}"
        label = f"{name}, RAMDocs strict set match against Plain RAG"
        report.value(label, ours, value, "app:xb")

    mine = rows(
        ANALYSIS / "pipeline-exaone_8b/per_question.csv", OURS, "ConflictBank-500"
    )
    path = tree / MATRIX / "exaone_8b/per_question_engine.csv"
    hers = rows(path, "robust_keyword", "ConflictBank-500")
    abstained = {q for q, r in hers.items() if r["abstained"] == "1"}
    only_ours = [
        q
        for q in mine
        if mine[q]["answer_match"] == "1" and hers[q]["answer_match"] == "0"
    ]
    answered = [q for q in mine if q not in abstained]
    b = sum(
        hers[q]["answer_match"] == "1" and mine[q]["answer_match"] == "0"
        for q in answered
    )
    c = sum(
        mine[q]["answer_match"] == "1" and hers[q]["answer_match"] == "0"
        for q in answered
    )
    ours = [
        f"{len(abstained)} of {len(hers)}",
        f"{sum(q in abstained for q in only_ours)} of {len(only_ours)}",
        f"{len(answered)}, b/c = {b}/{c}",
    ]
    for (label, value), where, mine_value in zip(robust, places, ours):
        report.value(label, mine_value, value, where)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="exit 1 on a mismatch")
    args = parser.parse_args(argv)
    tree = os.environ.get("BASELINE_TREE")
    tree = Path(tree) if tree else None
    if tree is not None and not tree.is_dir():
        print(f"refused: {tree} is unreadable here", file=sys.stderr)
        return 1
    if tree is not None:
        missing = [path for path in SCORED_ROWS if not (tree / path).is_file()]
        if missing:
            print(
                f"refused: {tree} lacks {missing[0]}; BASELINE_TREE must name the"
                " folder of the baseline runs (backbones/README.md, Settings)",
                file=sys.stderr,
            )
            return 1
    report = Report()
    from_the_scored_files(report)
    from_her_tree(tree, report)
    return report.close(args.check)


if __name__ == "__main__":
    sys.exit(main())
