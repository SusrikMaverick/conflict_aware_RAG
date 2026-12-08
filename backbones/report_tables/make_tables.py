"""Build the report's cross-backbone LaTeX tables from the scored files, read-only.

Sources, relative to the folder above this script:
  analysis/pipeline-<key>/summary.csv        answer match, strict set, labeled wrong
  analysis/pipeline-<key>/per_question.csv   per-question outcomes (cross-backbone tests)
  analysis/pairs/<key>/pairs.csv, pairs.json, pairs.md   paired tests and test counts
  runs/pipeline-<key>/full/<method>/finished.json, run_manifest.json   gates, serving
and, for the labeled-wrong table (xb-app-wrong.tex) only, the baseline matrix's readout
in the folder of the baseline runs (BASELINE_TREE):
analysis/external_matrix_20261124/Results_Readout.md and its
exaone_8b/summary_engine.csv and summary_truthful.csv. Without BASELINE_TREE that table
is skipped.

Every number a table prints comes from these files. The script also asserts the values
the report quotes, so a drifted file stops the build.

    python3 report_tables/make_tables.py --out DIR

Writes DIR/*.tex and prints a check log.
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANA = ROOT / "analysis"
RUNS = ROOT / "runs"
OUT = None  # set by main() from --out
# The baseline matrix's folder in the baseline tree; only xb-app-wrong.tex reads it.
XIAOYI_XA = (
    Path(os.environ["BASELINE_TREE"]) / "analysis/external_matrix_20261124"
    if os.environ.get("BASELINE_TREE")
    else None
)

DATASETS = ("RAMDocs", "RGB", "ConflictBank-500")
SHORT = {"RAMDocs": "RAMDocs", "RGB": "RGB", "ConflictBank-500": "ConflictBank-500"}

# key, table label, weights label (table75_rows.csv `precision`), paired?
BACKBONES = [
    ("qwen25_7b", "Qwen2.5-7B", True),
    ("qwen3_32b", "Qwen3-32B-AWQ", True),
    ("qwen35_35b", "Qwen3.5-35B-A3B", True),
    ("exaone_8b", "EXAONE-3.5-7.8B", True),
    ("gemma4_31b", "Gemma-4-31B", False),
    ("llama33_70b_fp8", "Llama-3.3-70B", False),
    ("deepseek_v4_flash", "DeepSeek-V4-Flash", False),
]
NAME = {k: n for k, n, _ in BACKBONES}
PAIRED = [k for k, _, paired in BACKBONES if paired]
# tab:xb-match footnotes: a, the Qwen2.5-7B rerun; b, a recorded waiver
FOOTNOTE = {"qwen25_7b": "$^{a}$", "exaone_8b": "$^{b}$", "llama33_70b_fp8": "$^{b}$"}

BASELINE_ORDER = [
    "Plain RAG",
    "MADAM-RAG",
    "Self-reflection",
    "Astute RAG (structured)",
    "FaithfulRAG (adapted)",
    "TrustRAG (adapted)",
    "RobustRAG (keyword)",
    "TruthfulRAG (label-free)",
]
# The report's own names (tab:benchmark-results), plus TruthfulRAG.
BASELINE_LABEL = {
    "Plain RAG": "Plain RAG",
    "MADAM-RAG": "MADAM-RAG",
    "Self-reflection": "Self-reflection",
    "Astute RAG (structured)": "Astute RAG",
    "FaithfulRAG (adapted)": "FaithfulRAG",
    "TrustRAG (adapted)": "TrustRAG",
    "RobustRAG (keyword)": "RobustRAG (Keyword)",
    "TruthfulRAG (label-free)": "TruthfulRAG (label-free)",
}
METHODS = ("evidence_map", "evidence_map_memory")


def rel(path):
    return str(Path(path).relative_to(ROOT))


def read_csv_lines(path):
    """Rows with their 1-based line numbers (header is line 1)."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for i, r in enumerate(rows, start=2):
        r["_line"] = i
    return rows


def summary(key, dirname=None):
    path = ANA / (dirname or f"pipeline-{key}") / "summary.csv"
    out = {}
    for r in read_csv_lines(path):
        assert (
            int(r["n"])
            == {"RAMDocs": 500, "RGB": 100, "ConflictBank-500": 500}[r["dataset"]]
        )
        assert int(r["failed"]) == 0, (key, r)
        out[(r["dataset"], r["method"])] = r
    assert len(out) == 6, key
    return path, out


def p_exact(b, c):
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def fmt_p(p):
    """Two significant digits (three between 0.001 and 0.01, where thresholds sit)."""
    if p >= 0.995:
        return "1"
    if p >= 0.01:
        return f"{p:#.2g}"
    if p >= 0.001:
        return f"{p:#.3g}"
    mant, exp = f"{p:.1e}".split("e")
    return f"${mant}{{\\times}}10^{{{int(exp)}}}$"


def pct(x, n):
    return f"{100 * x / n:.1f}"


def verdict(b, c, p, alpha):
    if p < alpha:
        return "beats" if c > b else "loses"
    return "ns"


MARK = {"beats": "$\\uparrow$", "loses": "$\\downarrow$", "ns": ""}


def load_pairs(key):
    d = ANA / "pairs" / key
    meta = json.loads((d / "pairs.json").read_text())
    alpha = meta["tests"]["bonferroni"]
    rows = read_csv_lines(d / "pairs.csv")
    assert len(rows) == meta["tests"]["m"]
    md_lines = (d / "pairs.md").read_text().splitlines()
    cells = {}
    for r in rows:
        b, c, p = int(r["baseline_only"]), int(r["ours_only"]), float(r["mcnemar_p"])
        assert math.isclose(p, p_exact(b, c), rel_tol=1e-9), (key, r)
        # the pairs.md line carrying this row
        needle = f"| {r['baseline_name']} | {r['dataset']} | {r['n']} |"
        section = 0 if r["ours"] == "evidence_map" else 1
        hits = [i + 1 for i, line in enumerate(md_lines) if line.startswith(needle)]
        assert len(hits) == 2, (key, needle, hits)
        r["_md_line"] = hits[section]
        cells[(r["ours"], r["baseline_name"], r["dataset"])] = dict(
            b=b, c=c, p=p, v=verdict(b, c, p, alpha), row=r
        )
    return d, meta, alpha, cells


def holm_rejections(ps, alpha=0.05):
    ps = sorted(ps)
    m = len(ps)
    k = 0
    for i, p in enumerate(ps):
        if p <= alpha / (m - i):
            k += 1
        else:
            break
    return k


def per_question(dirname, method="evidence_map"):
    path = ANA / dirname / "per_question.csv"
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["method"] == method:
                out[r["question_id"]] = (r["dataset"], int(r["answer_match"]))
    assert len(out) == 1100, dirname
    return path, out


def receipt(key, method):
    path = RUNS / f"pipeline-{key}" / "full" / method / "finished.json"
    return path, json.loads(path.read_text())


def manifest(key):
    path = RUNS / f"pipeline-{key}" / "run_manifest.json"
    man = json.loads(path.read_text())
    return path, man.get("protocol", man)


def write(name, text):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(text)
    print("wrote", OUT / name)


# ---------------------------------------------------------------- the values the report quotes

DOC_MATCH = {  # evidence_map / +memory answer-match counts
    "qwen35_35b": {
        "ConflictBank-500": (118, 117),
        "RAMDocs": (213, 211),
        "RGB": (55, 55),
    },
    "qwen3_32b": {
        "ConflictBank-500": (127, 127),
        "RAMDocs": (174, 173),
        "RGB": (44, 46),
    },
    "qwen25_7b": {
        "ConflictBank-500": (115, 112),
        "RAMDocs": (141, 142),
        "RGB": (39, 39),
    },
    "exaone_8b": {
        "ConflictBank-500": (125, 125),
        "RAMDocs": (136, 136),
        "RGB": (24, 24),
    },
    "gemma4_31b": {
        "ConflictBank-500": (165, 166),
        "RAMDocs": (247, 249),
        "RGB": (49, 48),
    },
    "llama33_70b_fp8": {
        "ConflictBank-500": (249, 251),
        "RAMDocs": (198, 199),
        "RGB": (64, 65),
    },
    "deepseek_v4_flash": {
        "ConflictBank-500": (205, 204),
        "RAMDocs": (227, 226),
        "RGB": (64, 65),
    },
}
DOC_GATES = {  # evidence_map full runs: calls, capped, unreadable, dropped, kept+dropped, fallback
    "qwen25_7b": (8376, 1, 16, 53, 3118, 19),
    "exaone_8b": (6773, 376, 151, 560, 2850, 332),
    "gemma4_31b": (8299, 21, 6, 3, 3377, 5),
    "llama33_70b_fp8": (8144, 6, 64, 16, 3236, 6),
    "deepseek_v4_flash": (7988, 2, 2, 22, 3211, 0),
    "qwen35_35b": (7324, 15, 8, 4, 3318, 3),
    "qwen3_32b": (7445, 1, 3, 18, 3256, 0),
}
DOC_VS7B = (
    {  # against the team's original Qwen2.5-7B rows: b/c per dataset (CB, RAMDocs, RGB)
        "qwen25_7b": ((5, 8), (10, 10), (3, 1)),
        "exaone_8b": ((66, 79), (56, 51), (28, 11)),
        "gemma4_31b": ((43, 96), (26, 132), (20, 28)),
        "llama33_70b_fp8": ((36, 173), (37, 94), (12, 35)),
        "deepseek_v4_flash": ((37, 130), (23, 109), (11, 34)),
        "qwen35_35b": ((58, 64), (24, 96), (15, 29)),
        "qwen3_32b": ((48, 63), (32, 65), (17, 20)),
    }
)


def labeled_wrong(sums, pairs, log):
    """The labeled-wrong table: the pipeline's counts against the range over the
    baselines on the same backbone, from the baseline matrix's readout (read-only),
    whose answer match must equal the paired baseline counts and whose EXAONE rows must
    equal her own summaries."""
    readout = XIAOYI_XA / "Results_Readout.md"
    model_of = {
        "Qwen2.5-7B BF16": "qwen25_7b",
        "Qwen3-32B AWQ": "qwen3_32b",
        "Qwen3.5-35B-A3B GPTQ": "qwen35_35b",
        "EXAONE-3.5-7.8B AWQ": "exaone_8b",
    }
    base = {}
    ds = None
    for i, line in enumerate(readout.read_text().splitlines(), start=1):
        if line.startswith("## Run status"):
            break
        for d_ in DATASETS:
            if line.startswith(f"## {d_}:"):
                ds = d_
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells[0] not in model_of:
            continue
        key = model_of[cells[0]]
        n = int(cells[2])
        cnt = lambda j: round(float(cells[j].rstrip("%")) * n / 100)  # noqa: E731
        base.setdefault((key, ds), []).append(
            dict(name=cells[1], match=cnt(3), strict=cnt(4), wrong=cnt(5), line=i)
        )
    for key in PAIRED:
        nb = len({b for (_, b, _) in pairs[key][3]})
        for ds in DATASETS:
            assert len(base[(key, ds)]) == nb, (key, ds)
            # the readout's answer match equals the paired baseline counts
            for b in base[(key, ds)]:
                pb = [
                    v
                    for (m, bn, d2), v in pairs[key][3].items()
                    if m == "evidence_map"
                    and d2 == ds
                    and BASELINE_LABEL[bn].split(" (")[0] == b["name"].split(" (")[0]
                ]
                assert (
                    len(pb) == 1
                    and int(pb[0]["row"]["baseline_answer_match"]) == b["match"]
                ), (key, ds, b)
    # Her EXAONE-7.8B rows: all three counts equal her own summaries, which
    # reports/pair_baselines.py's rescoring of her records reproduces.
    short = {
        v["row"]["baseline"]: BASELINE_LABEL[v["row"]["baseline_name"]].split(" (")[0]
        for v in pairs["exaone_8b"][3].values()
    }
    for leg in ("engine", "truthful"):
        for r in read_csv_lines(XIAOYI_XA / "exaone_8b" / f"summary_{leg}.csv"):
            (b,) = [
                b
                for b in base[("exaone_8b", r["dataset"])]
                if b["name"].split(" (")[0] == short[r["method"]]
            ]
            assert (b["match"], b["strict"], b["wrong"]) == (
                int(r["answer_match"]),
                int(r["strict_set"]),
                int(r["labeled_wrong"]),
            ), (r, b)
    # the caption's "eight on Qwen2.5-7B and EXAONE-3.5-7.8B, seven on the others"
    assert [len(base[(k, "RGB")]) for k in PAIRED] == [8, 7, 7, 8], PAIRED
    lines = [
        "% Generated by report_tables/make_tables.py; do not edit by hand.",
        "% Baselines: BASELINE_TREE/analysis/external_matrix_20261124/"
        "Results_Readout.md"
        " (read-only), lines given per row;",
        "% pipeline: analysis/pipeline-<key>/summary.csv lines 4, 6, 2 (evidence_map).",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrrrrrr@{}}",
        "\\toprule",
        " & \\multicolumn{2}{c}{RAMDocs (500)} & \\multicolumn{2}{c}{RGB (100)}"
        " & \\multicolumn{2}{c}{ConflictBank-500 (500)} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}",
        "Backbone & Pipe. & Baselines & Pipe. & Baselines & Pipe. & Baselines \\\\",
        "\\midrule",
    ]
    above_all = 0
    notes = []
    for key in PAIRED:
        s_ = sums[key][1]
        row = [NAME[key]]
        src = []
        for ds in DATASETS:
            mine = int(s_[(ds, "evidence_map")]["labeled_wrong"])
            bl = base[(key, ds)]
            lo, hi = min(b["wrong"] for b in bl), max(b["wrong"] for b in bl)
            above = [
                (b["name"].split(" (")[0], b["wrong"]) for b in bl if b["wrong"] >= mine
            ]
            mark = ""
            if above:
                notes.append((NAME[key], ds, mine, sorted(above, key=lambda t: -t[1])))
                mark = f"$^{{{chr(ord('a') + len(notes) - 1)}}}$"
            else:
                above_all += 1
            row += [str(mine), f"{lo}--{hi}{mark}"]
            src.append(
                f"{SHORT[ds]} readout:"
                + ",".join(str(b["line"]) for b in bl)
                + f" summary.csv:{s_[(ds, 'evidence_map')]['_line']}"
            )
        lines.append(" & ".join(row) + " \\\\  % " + "; ".join(src))
    ncells = 3 * len(PAIRED)
    log.append(
        f"labeled wrong: pipeline above every baseline in {above_all} of {ncells} cells"
    )
    note_text = " ".join(
        f"$^{{{chr(ord('a') + i)}}}${name}, {ds}: "
        + " and ".join(f"{n} {w}" for n, w in above)
        + f", against the pipeline's {mine}."
        for i, (name, ds, mine, above) in enumerate(notes)
    )
    lines += [
        "\\bottomrule",
        "\\end{tabular*}",
        "\\caption{Questions whose output keeps a dataset-labeled wrong answer (lower is"
        " better): the pipeline without memory (Pipe.) and the range over the baselines run"
        " on the same backbone (eight on Qwen2.5-7B and EXAONE-3.5-7.8B, seven on the others)."
        f" The pipeline keeps more than every baseline in {above_all} of the {ncells} cells;"
        " the exceptions are marked."
        " " + note_text + "}",
        "\\label{tab:xb-app-wrong}",
        "\\end{table*}",
        "",
    ]
    write("xb-app-wrong.tex", "\n".join(lines))


def main(argv=None):
    global OUT
    parser = argparse.ArgumentParser(
        description="Build the report's cross-backbone tables."
    )
    parser.add_argument("--out", required=True, help="folder for the .tex tables")
    OUT = Path(parser.parse_args(argv).out)
    log = []
    sums = {}
    for key, name, _ in BACKBONES:
        path, s = summary(key)
        sums[key] = (path, s)
        for ds in DATASETS:
            got = (
                int(s[(ds, "evidence_map")]["answer_match"]),
                int(s[(ds, "evidence_map_memory")]["answer_match"]),
            )
            assert got == DOC_MATCH[key][ds], (key, ds, got)
    tpath, team = summary("qwen25_7b", dirname="qwen25_7b-teammate_20261115")
    log.append("summary.csv: 42 cells match the verified docs; 0 failed")

    # largest +memory move in any cell
    moves = {
        (k, ds): abs(
            int(sums[k][1][(ds, "evidence_map")]["answer_match"])
            - int(sums[k][1][(ds, "evidence_map_memory")]["answer_match"])
        )
        for k, _, _ in BACKBONES
        for ds in DATASETS
    }
    worst = max(moves.values())
    assert worst == 3, worst  # the xb-match caption says "at most three questions"
    log.append(
        f"+memory changes the answer-match count by at most {worst} in a cell: "
        f"{[k for k, v in moves.items() if v == worst]}"
    )
    # The net count is not the number of questions whose outcome changes: count those too.
    flips = {}
    for k, _, _ in BACKBONES:
        _, em = per_question(f"pipeline-{k}", "evidence_map")
        _, mem = per_question(f"pipeline-{k}", "evidence_map_memory")
        for ds in DATASETS:
            flips[(k, ds)] = sum(
                1 for q in em if em[q][0] == ds and em[q][1] != mem[q][1]
            )
    most = max(flips.values())
    log.append(
        f"+memory changes the answer-match outcome of at most {most} questions in a cell: "
        f"{[k for k, v in flips.items() if v == most]}"
    )

    # ------------------------------------------------ Table: answer match (main text)
    lines = [
        "% Generated by report_tables/make_tables.py; do not edit by hand.",
        "% Answer match (answer_boundary_v2), all 1,100 questions, evidence_map / evidence_map_memory.",
    ]
    for key, name, _ in BACKBONES:
        path, s = sums[key]
        lines.append(f"% {name}: {rel(path)}:2-7")
    lines += [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{2.8pt}",
        "\\begin{tabular}{@{}lrrrrrr@{}}",
        "\\toprule",
        " & \\multicolumn{2}{c}{RAMDocs} & \\multicolumn{2}{c}{RGB} & \\multicolumn{2}{c}{CB-500} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}",
        "Backbone & w/o & w/ & w/o & w/ & w/o & w/ \\\\",
        "\\midrule",
        "\\multicolumn{7}{@{}l}{\\textit{Baselines also run on this backbone}} \\\\",
    ]
    for key, name, paired in BACKBONES:
        if not paired:
            continue
        s = sums[key][1]
        cells = []
        for ds in DATASETS:
            for m in METHODS:
                r = s[(ds, m)]
                cells.append(pct(int(r["answer_match"]), int(r["n"])))
        lines.append(f"{name}{FOOTNOTE.get(key, '')} & " + " & ".join(cells) + " \\\\")
    lines += [
        "\\addlinespace[2pt]",
        "\\multicolumn{7}{@{}l}{\\textit{Pipeline only}} \\\\",
    ]
    for key, name, paired in BACKBONES:
        if paired:
            continue
        s = sums[key][1]
        cells = []
        for ds in DATASETS:
            for m in METHODS:
                r = s[(ds, m)]
                cells.append(pct(int(r["answer_match"]), int(r["n"])))
        lines.append(f"{name}{FOOTNOTE.get(key, '')} & " + " & ".join(cells) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Answer match (\\%) on all 1,100 questions without (w/o) and with (w/)"
        " \\texttt{-{}-memory}, which changes the count by at most three questions per"
        " cell; no question failed. CB-500: ConflictBank-500. $^{a}$Rerun; the original rows give 28.2, 41.0"
        " and 22.4 (w/o). $^{b}$Recorded waiver. More metrics: Table~\\ref{tab:xb-app-metrics}.}",
        "\\label{tab:xb-match}",
        "\\end{table}",
        "",
    ]
    # the original rows quoted in the footnote
    assert int(team[("RAMDocs", "evidence_map")]["answer_match"]) == 141
    assert int(team[("RGB", "evidence_map")]["answer_match"]) == 41
    assert int(team[("ConflictBank-500", "evidence_map")]["answer_match"]) == 112
    write("xb-match.tex", "\n".join(lines))

    # ------------------------------------------------ pairs: verdicts and full tables
    pairs = {}
    for key in PAIRED:
        pairs[key] = load_pairs(key)
    team_pairs = load_pairs("qwen25_7b-teammate_20261115")

    counts = {}
    for key, (d, meta, alpha, cells) in pairs.items():
        names = sorted({b for (_, b, _) in cells}, key=BASELINE_ORDER.index)
        for m in METHODS:
            for ds in DATASETS:
                c = {"beats": 0, "ns": 0, "loses": 0}
                for b in names:
                    c[cells[(m, b, ds)]["v"]] += 1
                counts[(key, m, ds)] = c
        same = all(
            cells[("evidence_map", b, ds)]["v"]
            == cells[("evidence_map_memory", b, ds)]["v"]
            for b in names
            for ds in DATASETS
        )
        rejected = sum(1 for v in cells.values() if v["v"] != "ns")
        holm = holm_rejections([v["p"] for v in cells.values()])
        log.append(
            f"{key}: {meta['tests']['m']} tests, alpha {alpha:.5f}, Bonferroni rejects "
            f"{rejected}, Holm rejects {holm}; +memory same verdict in every cell: {same}"
        )
        for ds in DATASETS:
            log.append(
                f"   {key} {ds}: evidence_map {counts[(key, 'evidence_map', ds)]}"
                f" | +memory {counts[(key, 'evidence_map_memory', ds)]}"
            )
    # where the teammate 7B rows change a verdict
    diffs = []
    for k, v in pairs["qwen25_7b"][3].items():
        w = team_pairs[3][k]
        if v["v"] != w["v"]:
            diffs.append((k, v["v"], w["v"], w["b"], w["c"], w["p"]))
    log.append(
        f"qwen25_7b rerun vs teammate rows: verdicts differ in {len(diffs)} cells: {diffs}"
    )

    # Holm cells beyond Bonferroni, per backbone
    for key, (d, meta, alpha, cells) in pairs.items():
        ps = sorted(((v["p"], k) for k, v in cells.items()))
        m = len(ps)
        extra = []
        for i, (p, k) in enumerate(ps):
            if p <= 0.05 / (m - i):
                if p >= alpha:
                    extra.append((k, p))
            else:
                break
        log.append(f"{key}: Holm adds {extra}")

    # main-text verdict table
    lines = [
        "% Generated by report_tables/make_tables.py; do not edit by hand.",
        "% Verdict counts per dataset, evidence_map (evidence_map_memory falls in the same verdict in every cell).",
    ]
    for key, (d, meta, alpha, cells) in pairs.items():
        lines.append(
            f"% {NAME[key]}: {rel(d / 'pairs.md')} (tests m={meta['tests']['m']}, "
            f"threshold {alpha:.5f}, from pairs.json)"
        )
    lines += [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{@{}lcccc@{}}",
        "\\toprule",
        "Backbone & $k$ & RAMDocs & RGB & CB-500 \\\\",
        "\\midrule",
    ]
    for key in PAIRED:
        d, meta, alpha, cells = pairs[key]
        nb = len({b for (_, b, _) in cells})
        parts = []
        for ds in DATASETS:
            c = counts[(key, "evidence_map", ds)]
            parts.append(f"{c['beats']}/{c['ns']}/{c['loses']}")
        lines.append(f"{NAME[key]} & {nb} & " + " & ".join(parts) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Paired verdicts against the $k$ baselines on the same backbone, as"
        " \\emph{beats}/\\emph{not significant}/\\emph{loses to}; \\texttt{-{}-memory}"
        " gets the same verdicts. Per-baseline tests: Tables~"
        + ", ".join(f"\\ref{{tab:xb-app-pairs-{k}}}" for k in PAIRED[:-1])
        + f" and \\ref{{tab:xb-app-pairs-{PAIRED[-1]}}}.}}",
        "\\label{tab:xb-verdicts}",
        "\\end{table}",
        "",
    ]
    write("xb-verdicts.tex", "\n".join(lines))

    # appendix: one pairs table per backbone
    captions = {
        "qwen25_7b": (
            "Qwen2.5-7B: the pipeline (rerun) against eight baselines on the same"
            " checkpoint. 48 tests; Bonferroni threshold $0.05/48 = 0.00104$."
        ),
        "qwen3_32b": (
            "Qwen3-32B-AWQ: the pipeline against seven baselines on the same checkpoint"
            " revision (TruthfulRAG did not run). 42 tests; Bonferroni threshold"
            " $0.05/42 = 0.00119$."
        ),
        "qwen35_35b": (
            "Qwen3.5-35B-A3B (GPTQ Int4): the pipeline against seven baselines on the same"
            " checkpoint revision (TruthfulRAG did not run). 42 tests; Bonferroni threshold"
            " $0.05/42 = 0.00119$."
        ),
        "exaone_8b": (
            "EXAONE-3.5-7.8B (AWQ): the pipeline against eight baselines on the same"
            " checkpoint revision, both sides served by vLLM 0.17.1 with up to 4 concurrent"
            " requests. 48 tests; Bonferroni threshold $0.05/48 = 0.00104$."
        ),
    }
    for key in PAIRED:
        d, meta, alpha, cells = pairs[key]
        names = sorted({b for (_, b, _) in cells}, key=BASELINE_ORDER.index)
        lines = [
            "% Generated by report_tables/make_tables.py; do not edit by hand.",
            f"% Source: {rel(d / 'pairs.md')}; pairs.csv/pairs.json same folder.",
        ]
        lines += [
            "\\begin{table*}[t]",
            "\\centering",
            "\\small",
            "\\setlength{\\tabcolsep}{4pt}",
            "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llrrrrrrrrr@{}}",
            "\\toprule",
            " & & \\multicolumn{3}{c}{RAMDocs (500)} & \\multicolumn{3}{c}{RGB (100)}"
            " & \\multicolumn{3}{c}{ConflictBank-500 (500)} \\\\",
            "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(l){9-11}",
            "Variant & Baseline & $b$ & $c$ & $p$ & $b$ & $c$ & $p$ & $b$ & $c$ & $p$ \\\\",
            "\\midrule",
        ]
        for m in METHODS:
            label = "Pipe." if m == "evidence_map" else "+mem"
            for i, b in enumerate(names):
                row = [label if i == 0 else "", BASELINE_LABEL[b]]
                src = []
                for ds in DATASETS:
                    x = cells[(m, b, ds)]
                    row += [str(x["b"]), str(x["c"]), fmt_p(x["p"]) + MARK[x["v"]]]
                    src.append(str(x["row"]["_md_line"]))
                lines.append(
                    " & ".join(row) + " \\\\" + f"  % pairs.md:{','.join(src)}"
                )
            if m == "evidence_map":
                lines.append("\\addlinespace[3pt]")
        ours = sums[key][1]
        own = ", ".join(
            f"{SHORT[ds]} {int(ours[(ds, 'evidence_map')]['answer_match'])}"
            f"/{int(ours[(ds, 'evidence_map_memory')]['answer_match'])}"
            for ds in DATASETS
        )
        lines += [
            "\\bottomrule",
            "\\end{tabular*}",
            "\\caption{"
            + captions[key]
            + " $b$: questions the baseline answers correctly"
            " and the pipeline misses; $c$: the reverse; $p$: exact two-sided McNemar,"
            " uncorrected. $\\uparrow$: the pipeline beats the baseline (below the threshold,"
            " $c > b$); $\\downarrow$: it loses to the baseline; no mark: not significant."
            f" Pipeline answer match without/with memory: {own}.}}",
            f"\\label{{tab:xb-app-pairs-{key}}}",
            "\\end{table*}",
            "",
        ]
        write(f"xb-app-pairs-{key}.tex", "\n".join(lines))

    # ------------------------------------------------ appendix: answer match / strict / wrong
    lines = [
        "% Generated by report_tables/make_tables.py; do not edit by hand.",
        "% Counts from analysis/pipeline-<key>/summary.csv lines 2-7 and",
        "% analysis/qwen25_7b-teammate_20261115/summary.csv lines 2-7.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llrrrrrrrrr@{}}",
        "\\toprule",
        " & & \\multicolumn{3}{c}{RAMDocs (500)} & \\multicolumn{3}{c}{RGB (100)}"
        " & \\multicolumn{3}{c}{ConflictBank-500 (500)} \\\\",
        "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(l){9-11}",
        "Backbone & Variant & Match & Strict & Wrong & Match & Strict & Wrong & Match & Strict & Wrong \\\\",
        "\\midrule",
    ]
    rows_spec = [(k, n) for k, n, _ in BACKBONES]
    rows_spec.insert(1, ("qwen25_7b-teammate", "Qwen2.5-7B, original"))
    for key, name in rows_spec:
        if key == "qwen25_7b-teammate":
            path = ANA / "qwen25_7b-teammate_20261115" / "summary.csv"
            s = team
        else:
            path, s = sums[key]
        for j, m in enumerate(METHODS):
            row = [name if j == 0 else "", "Pipe." if m == "evidence_map" else "+mem"]
            for ds in DATASETS:
                r = s[(ds, m)]
                row += [r["answer_match"], r["strict_set"], r["labeled_wrong"]]
            lines.append(
                " & ".join(row)
                + f" \\\\  % {rel(path)}:"
                + ",".join(str(s[(ds, m)]["_line"]) for ds in DATASETS)
            )
        if key in ("qwen35_35b",):
            lines.append("\\midrule")
    lines += [
        "\\bottomrule",
        "\\end{tabular*}",
        "\\caption{The pipeline's own counts under \\texttt{answer\\_boundary\\_v2} on all"
        " 1,100 questions. Match: answer match; Strict: strict set match; Wrong: questions"
        " whose output keeps a dataset-labeled wrong answer (lower is better). The original"
        " Qwen2.5-7B rows are the team's first pipeline rows on the same checkpoint; the"
        " other Qwen2.5-7B rows are the rerun used in the paired tests.}",
        "\\label{tab:xb-app-metrics}",
        "\\end{table*}",
        "",
    ]
    write("xb-app-metrics.tex", "\n".join(lines))

    # ------------------------------------------------ appendix: cross-backbone vs Qwen2.5-7B
    ref_path, ref = per_question("qwen25_7b-teammate_20261115")
    _, ref_rerun = per_question("pipeline-qwen25_7b")
    m_tests = 21
    alpha = 0.05 / m_tests
    order = [
        "qwen25_7b",
        "exaone_8b",
        "gemma4_31b",
        "llama33_70b_fp8",
        "deepseek_v4_flash",
        "qwen3_32b",
        "qwen35_35b",
    ]
    lines = [
        "% Generated by report_tables/make_tables.py; do not edit by hand.",
        f"% Recomputed from {rel(ref_path)} and analysis/pipeline-<key>/per_question.csv.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrrrrrrrrr@{}}",
        "\\toprule",
        " & \\multicolumn{3}{c}{RAMDocs (500)} & \\multicolumn{3}{c}{RGB (100)}"
        " & \\multicolumn{3}{c}{ConflictBank-500 (500)} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(l){8-10}",
        "Backbone & $b$ & $c$ & $p$ & $b$ & $c$ & $p$ & $b$ & $c$ & $p$ \\\\",
        "\\midrule",
    ]
    same_vs_rerun = True
    for key in order:
        dname = f"pipeline-{key}"
        _, o = per_question(dname)
        row = [NAME[key] + (" (rerun)" if key == "qwen25_7b" else "")]
        doc = dict(zip(("ConflictBank-500", "RAMDocs", "RGB"), DOC_VS7B[key]))
        for ds in DATASETS:
            qs = [q for q in ref if ref[q][0] == ds]
            b = sum(1 for q in qs if ref[q][1] and not o[q][1])
            c = sum(1 for q in qs if o[q][1] and not ref[q][1])
            assert (b, c) == doc[ds], (key, ds, b, c, doc[ds])
            p = p_exact(b, c)
            v = verdict(b, c, p, alpha)
            row += [str(b), str(c), fmt_p(p) + MARK[v]]
            if key != "qwen25_7b":
                b2 = sum(1 for q in qs if ref_rerun[q][1] and not o[q][1])
                c2 = sum(1 for q in qs if o[q][1] and not ref_rerun[q][1])
                if verdict(b2, c2, p_exact(b2, c2), alpha) != v:
                    same_vs_rerun = False
        lines.append(" & ".join(row) + " \\\\")
    log.append(
        f"cross-backbone verdicts identical with the 11-26 rerun as reference: {same_vs_rerun}"
    )
    lines += [
        "\\bottomrule",
        "\\end{tabular*}",
        "\\caption{Each backbone's pipeline against the team's original Qwen2.5-7B pipeline"
        " rows (both without memory), on the same questions. $b$: questions the Qwen2.5-7B"
        " rows answer correctly and the backbone misses; $c$: the reverse; $p$: exact"
        " two-sided McNemar, uncorrected. $\\uparrow$ ($\\downarrow$): the backbone scores"
        " higher (lower), below the Bonferroni threshold over these 21 tests,"
        " $0.05/21 = 0.00238$; no mark: not significant. Every verdict is the same with the"
        " rerun as the reference. Backbones differ in family, size, weight precision,"
        " architecture and serving at once, so a difference here is not a size effect.}",
        "\\label{tab:xb-vs7b}",
        "\\end{table*}",
        "",
    ]
    write("xb-app-vs7b.tex", "\n".join(lines))

    if XIAOYI_XA is None:
        log.append(
            "skipped xb-app-wrong.tex: set BASELINE_TREE"
            " (it reads the baseline readout)"
        )
    else:
        labeled_wrong(sums, pairs, log)

    # ------------------------------------------------ appendix: runs and gates
    labels = {}
    for key, name, _ in BACKBONES:
        rows = read_csv_lines(ANA / f"pipeline-{key}" / "table75_rows.csv")
        labels[key] = (rows[0]["model"], rows[0]["precision"])
    lines = [
        "% Generated by report_tables/make_tables.py; do not edit by hand.",
        "% Weights label: analysis/pipeline-<key>/table75_rows.csv (precision column).",
        "% Revision, vLLM version, max-num-seqs: runs/pipeline-<key>/run_manifest.json.",
        "% Gates: runs/pipeline-<key>/full/evidence_map/finished.json.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llllrrrrr@{}}",
        "\\toprule",
        "Backbone & Weights & Revision & vLLM, seqs & Calls & Capped & Unread. & Cards dropped & Text fallback \\\\",
        "\\midrule",
    ]
    for key, name, _ in BACKBONES:
        mpath, man = manifest(key)
        rpath, rec = receipt(key, "evidence_map")
        rev = man["backbone"]["revision"][:8]
        vllm = man["runtime"]["vllm_version"]
        argv = man["server_argv_masked"]
        seqs = argv[argv.index("--max-num-seqs") + 1]
        calls, capped, unread = rec["calls"], rec["capped"], rec["unreadable"]
        drop, total = rec["dropped_cards"], rec["kept_cards"] + rec["dropped_cards"]
        fb, q = rec["text_grouping_fallback"], rec["questions"]
        assert (calls, capped, unread, drop, total, fb) == DOC_GATES[key], key
        assert q == 1100 and not rec["errors"]

        def cell(x, n, limit):
            v = 100 * x / n
            s = "0" if x == 0 else ("$<$0.1" if v < 0.05 else f"{v:.1f}")
            return f"\\textbf{{{s}}}" if x / n > limit else s

        lines.append(
            " & ".join(
                [
                    name,
                    labels[key][1].replace("Int4", "4-bit"),
                    f"\\texttt{{{rev}}}",
                    f"{vllm}, {seqs}",
                    f"{calls:,}",
                    cell(capped, calls, 0.03),
                    cell(unread, calls, 0.03),
                    cell(drop, total, 0.15),
                    cell(fb, q, 0.10),
                ]
            )
            + f" \\\\  % {rel(rpath)}; {rel(mpath)}"
        )
    lines += [
        "\\midrule",
        "Gate (fails above) & & & & & 3 & 3 & 15 & 10 \\\\",
        "\\bottomrule",
        "\\end{tabular*}",
        "\\caption{Runs and readiness gates (full runs without memory). Capped and Unread.:"
        " \\% of calls cut at the output cap or with an unreadable reply; Cards dropped:"
        " \\% of fact cards dropped by the quote check; Text fallback: \\% of questions"
        " whose evidence map fell back to grouping by text match. Bold: above the gate."
        " Revision: the Hugging Face commit of the checkpoint; seqs: the server's"
        " maximum concurrent sequences. EXAONE-3.5-7.8B ran on an L40S with the vLLM 0.17.1"
        " build of the team's baseline matrix; the others ran on H200 GPUs with vLLM 0.32.0.}",
        "\\label{tab:xb-app-runs}",
        "\\end{table*}",
        "",
    ]
    write("xb-app-runs.tex", "\n".join(lines))

    print("\n".join(log))


if __name__ == "__main__":
    main()
