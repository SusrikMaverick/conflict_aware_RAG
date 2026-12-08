"""Tests for analysis/call_accounting.py: the appendix's call accounting of the 72B
pipeline run and of MADAM-RAG (section sec:formal, after Proposition prop:cost)."""

import sys
from pathlib import Path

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
        "on every question",
        "18.2",
        "3 to 39",
        "2 or 3",
        "1 to 3",
    ):
        assert f": {value} | report, sec:formal: {value} | equal" in out


def test_the_memory_run_in_place_of_the_documents_only_run_fails(monkeypatch):
    # With --memory every question makes one more call, the recall.
    monkeypatch.setattr(ca, "PIPELINE", "ramdocs-pipeline-forced-memory-vllm.jsonl")
    assert ca.main(["--check"]) == 1
