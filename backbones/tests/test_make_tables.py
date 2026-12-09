"""Tests for report_tables/make_tables.py, which builds the report's cross-backbone
LaTeX tables from the committed scored files and the 14 run receipts kept in git."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parents[1]
TREE = os.environ.get("BASELINE_TREE")
needs_the_baseline_tree = pytest.mark.skipif(
    not TREE or not Path(TREE).is_dir(),
    reason="the baseline tree is unreadable (BASELINE_TREE)",
)
# The nine tables that need no baseline tree, each with its LaTeX label
TABLES = {
    "xb-match.tex": "tab:xb-match",
    "xb-verdicts.tex": "tab:xb-verdicts",
    "xb-app-pairs-qwen25_7b.tex": "tab:xb-app-pairs-qwen25_7b",
    "xb-app-pairs-qwen3_32b.tex": "tab:xb-app-pairs-qwen3_32b",
    "xb-app-pairs-qwen35_35b.tex": "tab:xb-app-pairs-qwen35_35b",
    "xb-app-pairs-exaone_8b.tex": "tab:xb-app-pairs-exaone_8b",
    "xb-app-metrics.tex": "tab:xb-app-metrics",
    "xb-app-vs7b.tex": "tab:xb-vs7b",
    "xb-app-runs.tex": "tab:xb-app-runs",
}
# The rows of the runs-and-gates table, from each run's run_manifest.json and
# full/evidence_map/finished.json, without the LaTeX comment that names those files
RUNS_ROWS = [
    r"Qwen2.5-7B & BF16 & \texttt{a09a3545} & 0.32.0, 1 & 8,376 & $<$0.1 & 0.2 & 1.7"
    r" & 1.7 \\",
    r"Qwen3-32B-AWQ & AWQ 4-bit & \texttt{0499c3ac} & 0.32.0, 8 & 7,445 & $<$0.1"
    r" & $<$0.1 & 0.6 & 0 \\",
    r"Qwen3.5-35B-A3B & GPTQ 4-bit & \texttt{3af5ca29} & 0.32.0, 8 & 7,324 & 0.2 & 0.1"
    r" & 0.1 & 0.3 \\",
    r"EXAONE-3.5-7.8B & AWQ 4-bit & \texttt{f2699f35} & 0.17.1, 4 & 6,773"
    r" & \textbf{5.6} & 2.2 & \textbf{19.6} & \textbf{30.2} \\",
    r"Gemma-4-31B & BF16 & \texttt{842da379} & 0.32.0, 4 & 8,299 & 0.3 & 0.1 & 0.1"
    r" & 0.5 \\",
    r"Llama-3.3-70B & FP8 dynamic & \texttt{f50dbad2} & 0.32.0, 4 & 8,144 & 0.1 & 0.8"
    r" & 0.5 & 0.5 \\",
    r"DeepSeek-V4-Flash & FP8 + FP4 experts & \texttt{7872f01b} & 0.32.0, 4 & 7,988"
    r" & $<$0.1 & $<$0.1 & 0.7 & 0 \\",
]
KEYS = [
    "qwen25_7b",
    "qwen3_32b",
    "qwen35_35b",
    "exaone_8b",
    "gemma4_31b",
    "llama33_70b_fp8",
    "deepseek_v4_flash",
]


def make_tables(out, **settings):
    """make_tables.py --out `out` in a new interpreter, with the baseline tree only
    where `settings` give it."""
    env = {k: v for k, v in os.environ.items() if k != "BASELINE_TREE"}
    env.update(settings)
    command = [sys.executable, str(BASE / "report_tables/make_tables.py")]
    return subprocess.run(
        command + ["--out", str(out)],
        cwd=BASE,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )


def test_nine_tables_rebuild_from_the_committed_files(tmp_path):
    found = make_tables(tmp_path)
    assert found.returncode == 0, found.stderr
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(TABLES)
    for name, label in TABLES.items():
        assert f"\\label{{{label}}}" in (tmp_path / name).read_text(), name
    assert "skipped xb-app-wrong.tex: set BASELINE_TREE" in found.stdout


def test_the_runs_table_reads_the_receipts_kept_in_git(tmp_path):
    assert make_tables(tmp_path).returncode == 0
    lines = (tmp_path / "xb-app-runs.tex").read_text().splitlines()
    rows = [line.split("  % ") for line in lines if "  % runs/" in line]
    assert [row for row, _ in rows] == RUNS_ROWS
    assert [sources for _, sources in rows] == [
        f"runs/pipeline-{key}/full/evidence_map/finished.json;"
        f" runs/pipeline-{key}/run_manifest.json"
        for key in KEYS
    ]


@needs_the_baseline_tree
def test_the_labeled_wrong_table_reads_the_baseline_tree(tmp_path):
    found = make_tables(tmp_path, BASELINE_TREE=TREE)
    assert found.returncode == 0, found.stderr
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == sorted([*TABLES, "xb-app-wrong.tex"])
    wrong = (tmp_path / "xb-app-wrong.tex").read_text()
    assert "\\label{tab:xb-app-wrong}" in wrong
    readout = "BASELINE_TREE/analysis/external_matrix_20261124/Results_Readout.md"
    assert f"% Baselines: {readout}" in wrong
    assert "skipped" not in found.stdout
