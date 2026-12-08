"""Tests for analysis/ramdocs_72b_tests.py: the paired tests and counts the report
quotes about the four saved Qwen2.5-72B RAMDocs runs."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ramdocs_72b_tests as tests72  # noqa: E402


def test_holm_adjusts_step_down_in_input_order():
    assert tests72.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert tests72.holm([0.5, 0.6]) == pytest.approx([1.0, 1.0])


def test_check_passes_on_the_saved_runs(capsys):
    assert tests72.main(["--check"]) == 0
    out = capsys.readouterr().out
    assert "MISMATCH" not in out
    for quoted in ("108 / 53", "112 / 48", "81 / 54", "0.025", "0.016", "0.031"):
        assert f"report, sec:results: {quoted} | equal" in out
    for quoted in ("1.7e-05", "4.5e-07"):
        assert f"report, sec:results and sec:conclusion: {quoted} | equal" in out
    assert "306 | report, sec:results: 306 | equal" in out
    assert "p < 0.001 | report, abstract: p < 0.001 | equal" in out


def test_the_known_differences_are_stated(capsys):
    assert tests72.main([]) == 0
    out = capsys.readouterr().out
    assert "1.84 | report, sec:results: 1.83 | differs as known:" in out
    assert "1.67 | report, sec:results: 1.66 | differs as known:" in out
    assert "45 | report, sec:results: 0 | differs as known:" in out


def test_a_run_read_in_place_of_another_fails_the_check(monkeypatch, capsys):
    # MADAM-RAG's row read from the Plain RAG run: its counts no longer match
    monkeypatch.setitem(tests72.t1.RUNS, "MADAM-RAG", "ramdocs-baseline-vllm.jsonl")
    assert tests72.main(["--check"]) == 1
    assert "MISMATCH" in capsys.readouterr().out


def test_without_ramdocs_its_counts_are_skipped(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(tests72, "RAMDOCS", tmp_path / "RAMDocs_test.jsonl")
    assert tests72.main(["--check"]) == 0
    out = capsys.readouterr().out
    assert "skipped, RAMDocs not downloaded (analysis/README.md)" in out
    assert "257 / 243" not in out.replace("report, sec:results: 257 / 243", "")
