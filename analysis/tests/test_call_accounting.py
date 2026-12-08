"""Tests for analysis/call_accounting.py: the appendix's call accounting of the 72B
pipeline run and of MADAM-RAG (section sec:formal, after Proposition prop:cost)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import call_accounting as ca  # noqa: E402


def test_check_passes_on_the_saved_runs(capsys):
    assert ca.main(["--check"]) == 0
    out = capsys.readouterr().out
    assert "MISMATCH" not in out
    for value in (
        "8.38",
        "1.00 / 5.53 / 0.93",
        "0.25 / 0.43 / 0.24",
        "1.85",
        "0.92 (11%)",
        "0 / 0",
        "1 to 12",
        "one per document",
        "18.2",
        "3 to 39",
        "2 or 3",
        "1 to 3",
    ):
        assert f": {value} | report, sec:formal: {value} | equal" in out
    # the proposition's count, checked against the call log, quotes nothing
    assert (
        "consistency check of the trace against the call log: Proposition"
        " prop:cost's count equals the recorded calls on every question\n" in out
    )
    assert "on every question | report" not in out
    assert "check: 14 equal, 0 differ as known, 0 skipped, 0 mismatched" in out


def test_the_memory_run_in_place_of_the_documents_only_run_fails(monkeypatch):
    # With --memory every question makes one more call, the recall.
    monkeypatch.setattr(ca, "PIPELINE", "ramdocs-pipeline-forced-memory-vllm.jsonl")
    assert ca.main(["--check"]) == 1


def test_a_trace_that_disagrees_with_the_call_log_stops_it(monkeypatch):
    # One classifier label more in a trace than its run's label calls: on that
    # question the proposition's count no longer equals the recorded calls.
    load_run = ca.t1.load_run

    def tampered(file, inputs, ids):
        run = load_run(file, inputs, ids)
        if file == ca.PIPELINE:
            run[0]["trace"].setdefault("label", []).append({"by": "classifier"})
        return run

    monkeypatch.setattr(ca.t1, "load_run", tampered)
    with pytest.raises(SystemExit, match="Proposition prop:cost"):
        ca.main(["--check"])
