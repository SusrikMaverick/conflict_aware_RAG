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


def test_answers_per_parsed_output_and_the_memory_tier_equal_the_report(capsys):
    assert tests72.main(["--check"]) == 0
    out = capsys.readouterr().out
    for line in (
        "Plain RAG, over 481 parsed outputs: 1.84 | report, sec:results: 1.84 | equal",
        "MADAM-RAG, over 490 parsed outputs: 1.67 | report, sec:results: 1.67 | equal",
        "outputs that differ between the two runs: 1 | report, sec:results: 1 | equal",
        "the memory tier was tried: 45 | report, sec:results: 45 | equal",
        "the memory tier settled: 0 | report, sec:results: 0 | equal",
    ):
        assert line in out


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
    assert "check: 20 equal, 4 skipped, 0 mismatched" in out


def test_the_memory_tier_settles_only_on_its_own_basis(capsys):
    # The tier settles a contradiction only when the memory backs exactly one answer,
    # with the basis "the model's memory" (src/pipeline.py, adjudicate). Here it backs
    # both answers, so the forced choice settles it, and the tier settled none.
    tried = [
        {"evidence": "majority"},
        {"evidence": "memory", "backs": ["1867", "1743"]},
    ]
    adjudicated = {
        "tried": tried,
        "basis": "forced: the model's reading of the documents",
    }
    runs = {
        tests72.PIPELINE: {0: {"output": "same"}},
        tests72.MEMORY: {0: {"output": "same", "trace": {"adjudicate": [adjudicated]}}},
    }
    tests72.memory(runs, tests72.Report())
    out = capsys.readouterr().out
    assert "memory tier settled: 0 | report, sec:results: 0 | equal" in out
    adjudicated.update(basis="the model's memory")
    tests72.memory(runs, tests72.Report())
    assert "memory tier settled: 1 | report, sec:results: 0 | MISMATCH" in (
        capsys.readouterr().out
    )


def test_answers_are_counted_over_the_parsed_outputs_only(capsys):
    # 25 parsed lists with 46 answers (1.84) and one output the parser cannot read,
    # which stays out of the mean (46 over 26 would be 1.77); 3 with 5 answers (1.67)
    plain = [{"answers": 2, "failed": 0}] * 21 + [{"answers": 1, "failed": 0}] * 4
    madam = [{"answers": 2, "failed": 0}] * 2 + [{"answers": 1, "failed": 0}]
    scored = {
        tests72.PLAIN: plain + [{"answers": 0, "failed": 1}],
        tests72.MADAM: madam,
    }
    tests72.answers_per_parsed_output(scored, tests72.Report())
    out = capsys.readouterr().out
    assert "Plain RAG, over 25 parsed outputs: 1.84 | report, sec:results: 1.84" in out
    assert "MADAM-RAG, over 3 parsed outputs: 1.67 | report, sec:results: 1.67" in out
    assert "MISMATCH" not in out
