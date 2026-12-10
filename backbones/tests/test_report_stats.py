"""Tests for reports/report_stats.py: the cross-backbone statistics the report quotes
that the tables do not print."""

import csv
import os
import shutil
import sys
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "reports"))

import report_stats as rs  # noqa: E402

TREE = os.environ.get("BASELINE_TREE")
needs_her_tree = pytest.mark.skipif(
    not TREE or not Path(TREE).is_dir(),
    reason="the baseline tree is unreadable (BASELINE_TREE)",
)


def test_wilson_interval_and_two_proportion_z():
    low, high = rs.wilson(198, 500)
    assert (round(100 * low, 1), round(100 * high, 1)) == (35.4, 44.0)
    z, p = rs.two_proportion_z(198, 172, 500)
    assert (round(z, 2), round(p, 3)) == (1.70, 0.089)


def test_wald_interval_of_a_paired_difference():
    assert rs.wald_excludes_zero(10, 10, 100) is False
    assert rs.wald_excludes_zero(2, 20, 100) is True


def test_flips_to_the_threshold():
    assert rs.flips(32, 10, 0.05 / 48) == 1  # 31/10 is no longer significant
    assert rs.flips(0, 6, 0.05) == 1
    assert rs.flips(0, 4, 0.05) == 2


def test_check_passes_on_the_committed_files_without_her_tree(monkeypatch, capsys):
    monkeypatch.delenv("BASELINE_TREE", raising=False)
    assert rs.main(["--check"]) == 0
    out = capsys.readouterr().out
    assert "MISMATCH" not in out
    for line in (
        ": 198 of 500 (39.6%) | report, app:xb: 198 of 500 (39.6%) | equal",
        ": 35.4 to 44.0 | report, app:xb: 35.4 to 44.0 | equal",
        ": z = 1.70, p = 0.089 | report, app:xb: z = 1.70, p = 0.089 | equal",
        ": 3 of 10 | report, app:xb: 3 of 10 | equal",
        ": b/c = 32/10, p = 0.00094 | report, app:xb: b/c = 32/10, p = 0.00094 | equal",
        ": 1 | report, app:xb: 1 | equal",
    ):
        assert line in out
    assert "skipped, set BASELINE_TREE" in out
    # The final report gives eleven of the twelve in Appendix N (app:xb); only the
    # longer form of Section 6.3 (sec:xb) quotes RobustRAG's 291 abstentions.
    for line in (
        "(README.md) | report, app:xb: 113 against 110, p = 0.85",
        "(README.md) | report, app:xb: 133 against 147",
        "(README.md) | report, app:xb: 95 against 49, p = 2.2e-06",
        "(README.md) | report, sec:xb: 291 of 500",
    ):
        assert line in out
    assert out.count("| report, app:xb: ") == 11
    assert out.count("| report, sec:xb: ") == 1


@needs_her_tree
def test_check_passes_with_her_tree(capsys):
    assert rs.main(["--check"]) == 0
    out = capsys.readouterr().out
    for line in (
        ": 113 against 110, p = 0.85 | report, app:xb: 113 against 110, p = 0.85",
        ": 133 against 147 | report, app:xb: 133 against 147 | equal",
        ": 95 against 49, p = 2.2e-06 | report, app:xb: 95 against 49, p = 2.2e-06",
        ": 291 of 500 | report, sec:xb: 291 of 500 | equal",
        ": 76 of 105 | report, app:xb: 76 of 105 | equal",
        ": 209, b/c = 47/29 | report, app:xb: 209, b/c = 47/29 | equal",
    ):
        assert line in out
    assert "0 skipped, 0 mismatched" in out


def test_a_drifted_scored_file_fails_the_check(monkeypatch, tmp_path):
    monkeypatch.delenv("BASELINE_TREE", raising=False)
    analysis = tmp_path / "analysis"
    shutil.copytree(BASE / "analysis", analysis)
    summary = analysis / "pipeline-llama33_70b_fp8/summary.csv"
    with summary.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if (row["dataset"], row["method"]) == ("RAMDocs", "evidence_map"):
            row["answer_match"] = "199"
    with summary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    monkeypatch.setattr(rs, "ANALYSIS", analysis)
    assert rs.main(["--check"]) == 1


def test_a_tree_setting_that_names_no_tree_is_refused(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("BASELINE_TREE", str(tmp_path / "absent"))
    assert rs.main(["--check"]) == 1
    assert (
        f"refused: {tmp_path / 'absent'} is unreadable here" in capsys.readouterr().err
    )


def test_a_tree_without_the_scored_rows_is_refused_in_one_line(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setenv("BASELINE_TREE", str(tmp_path))
    assert rs.main(["--check"]) == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1
    assert err.startswith(
        f"refused: {tmp_path} lacks analysis/external_matrix_20261124/"
    )
    assert "per_question_engine.csv" in err and "backbones/README.md" in err
