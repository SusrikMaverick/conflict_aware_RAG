"""Tests for reports/report_check.py, which prints a script's values beside the
numbers the final report quotes and decides the exit status of --check."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reports"))

import report_check  # noqa: E402


def test_values_are_printed_beside_the_reports(capsys):
    report = report_check.Report()
    report.value("pipeline vs MADAM-RAG", "108 / 53", "108 / 53", "sec:results")
    line = capsys.readouterr().out
    assert "pipeline vs MADAM-RAG: 108 / 53" in line
    assert "report, sec:results: 108 / 53" in line and "equal" in line
    assert report.close(check=True) == 0


def test_a_different_value_fails_only_the_check(capsys):
    report = report_check.Report()
    report.value("strict set p", "0.026", "0.025", "sec:results")
    assert "MISMATCH" in capsys.readouterr().out
    assert report.close(check=False) == 0
    assert report.close(check=True) == 1
    assert "1 mismatched" in capsys.readouterr().out


def test_a_known_difference_passes_only_at_its_stated_value(capsys):
    known = ("1.84", "the report's value comes from an earlier parse")
    report = report_check.Report()
    report.value("answers per question", "1.84", "1.83", "sec:results", known=known)
    line = capsys.readouterr().out
    assert "differs as known: the report's value comes from an earlier parse" in line
    assert report.close(check=True) == 0
    report.value("answers per question", "1.85", "1.83", "sec:results", known=known)
    assert "MISMATCH" in capsys.readouterr().out
    assert report.close(check=True) == 1


def test_a_skipped_value_is_not_a_mismatch(capsys):
    report = report_check.Report()
    report.skip("without misinformation", "257", "sec:results", "RAMDocs not here")
    line = capsys.readouterr().out
    assert "without misinformation: skipped, RAMDocs not here" in line
    assert "report, sec:results: 257" in line
    assert report.close(check=True) == 0
    assert "1 skipped" in capsys.readouterr().out
