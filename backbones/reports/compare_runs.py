"""Compare two scored runs question by question (their per_question.csv files from
`run_pipeline_backbone.py score`).

For each dataset and method: answer match in each run, agreement of the whole scored
outcome (answer_match, strict_set, labeled_wrong, failed, abstained), and an exact
two-sided McNemar test on answer match. The Qwen2.5-7B calibration gate passes when
the outcome agrees on at least 85% of all rows and no cell has McNemar p < 0.05.

    python3 reports/compare_runs.py A/per_question.csv B/per_question.csv [--json OUT]
"""

import argparse
import collections
import csv
import json
import math

OUTCOME = ("answer_match", "strict_set", "labeled_wrong", "failed", "abstained")
GATE = dict(agreement=0.85, alpha=0.05)
COUNTS = ("n", "answer_match_a", "answer_match_b", "only_a", "only_b", "agreement")


def mcnemar(b, c):
    """Exact two-sided McNemar p: a binomial test of b discordant pairs against
    b + c at one half."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def load(path):
    with open(path, newline="") as f:
        return {
            (r["dataset"], r["method"], r["question_id"]): r for r in csv.DictReader(f)
        }


def compare(path_a, path_b):
    a, b = load(path_a), load(path_b)
    if set(a) != set(b):
        differ = len(set(a) ^ set(b))
        raise ValueError(f"the runs do not score the same questions ({differ} differ)")
    cells = collections.defaultdict(collections.Counter)
    for key in sorted(a):
        ra, rb = a[key], b[key]
        ma, mb = int(ra["answer_match"]), int(rb["answer_match"])
        cells[key[:2]].update(
            n=1,
            answer_match_a=ma,
            answer_match_b=mb,
            only_a=int(ma > mb),
            only_b=int(mb > ma),
            agreement=int(all(ra[f] == rb[f] for f in OUTCOME)),
        )
    rows = [
        dict(
            dataset=dataset,
            method=method,
            **{k: counts[k] for k in COUNTS},
            mcnemar_p=mcnemar(counts["only_a"], counts["only_b"]),
        )
        for (dataset, method), counts in sorted(cells.items())
    ]
    n = sum(r["n"] for r in rows)
    agreement = sum(r["agreement"] for r in rows) / n
    low = [f"{r['dataset']}/{r['method']}" for r in rows if r["mcnemar_p"] < 0.05]
    passed = agreement >= GATE["agreement"] and not low
    gate = dict(GATE, passed=passed, cells_below_alpha=low)
    return dict(
        a=str(path_a), b=str(path_b), n=n, agreement=agreement, cells=rows, gate=gate
    )


def table(result):
    lines = [
        "| Dataset | Method | n | Answer match A | Answer match B | Only A | Only B"
        " | Outcome agreement | McNemar p |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in result["cells"]:
        n = r["n"]
        lines.append(
            f"| {r['dataset']} | {r['method']} | {n}"
            f" | {r['answer_match_a']} ({100 * r['answer_match_a'] / n:.1f}%)"
            f" | {r['answer_match_b']} ({100 * r['answer_match_b'] / n:.1f}%)"
            f" | {r['only_a']} | {r['only_b']}"
            f" | {r['agreement']} ({100 * r['agreement'] / n:.1f}%)"
            f" | {r['mcnemar_p']:.3g} |"
        )
    gate = result["gate"]
    lines.append("")
    lines.append(
        f"Overall outcome agreement: {100 * result['agreement']:.2f}% of"
        f" {result['n']} rows. Gate (agreement >= {100 * gate['agreement']:.0f}% and no"
        f" McNemar p < {gate['alpha']}): {'PASS' if gate['passed'] else 'FAIL'}"
    )
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("a", help="per_question.csv of the reference run")
    p.add_argument("b", help="per_question.csv of the run compared with it")
    p.add_argument("--json", help="also write the result here")
    args = p.parse_args()
    result = compare(args.a, args.b)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=1)
            f.write("\n")
    print(table(result))
    return 0 if result["gate"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
