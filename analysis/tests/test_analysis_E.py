"""Tests for analysis/analysis_E_evidence_map.py: the trace of each wrong answer of the
72B pipeline run behind Table 28 (tab:wrong-mechanism), and its check mode."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analysis_E_evidence_map as E  # noqa: E402

needs_ramdocs = pytest.mark.skipif(
    not E.DATA.exists(), reason="RAMDocs not downloaded: see analysis/README.md"
)


@needs_ramdocs
def test_adjudications_split_the_two_kinds_of_forced_pick(capsys):
    assert E.main([]) == 0
    out = capsys.readouterr().out
    assert " 56  forced: the model's reading of the documents" in out
    assert "  4  forced: more independent sources" in out
    assert " 60  forced\n" not in out


@needs_ramdocs
def test_section_5_prints_the_table_6_extras_beside_the_report(capsys):
    assert E.main(["--check"]) == 0
    out = capsys.readouterr().out
    assert "MISMATCH" not in out
    section = out[out.index("[5]") :]
    for line in (
        "near-copy twin: 117 (38%) | report, app:pipeline72: 117 (38%) | equal",
        "8 / 6 / 3 | report, app:pipeline72: 8 / 6 / 3 | equal",
        "other facts / majority: 2 / 1 | report, app:pipeline72: 2 / 1 | equal",
        "forced pick: 0 | report, app:pipeline72: 0 | equal",
        "119 (69%) = 71 + 48 | report, app:pipeline72: 119 (69%) = 71 + 48 | equal",
        "forced choice: 56 | report, app:pipeline72: 56 | equal",
        "is not labeled wrong: 54 | report, app:pipeline72: 54 | equal",
    ):
        assert line in section
    assert "sec:results" not in out
    # counted by the documents' type instead: printed with no report value
    assert (
        "\n  for information, with no report value: by the documents' type, a document"
        " other than misinformation gives the standing answer in 53 of the 56; only"
        " misinformation documents give it in questions [45, 163, 409]\n"
    ) in section
    assert "check: 20 equal, 0 skipped, 0 mismatched" in out


@needs_ramdocs
def test_check_covers_sections_1_to_4(capsys):
    assert E.main(["--check"]) == 0
    out = capsys.readouterr().out
    checked = out[out.index("[check]") :]
    for line in (
        "194 (38.8%) | report, tab:preliminary-results: 194 (38.8%) | equal",
        "2.63 / 2.20 | report, app:pipeline72: 2.63 / 2.20 | equal",
        "document: 243 | report, app:pipeline72: 243 | equal",
        "127 of 307 (41%) | report, app:pipeline72: 127 of 307 (41%) | equal",
        "35 (20%) | report, tab:wrong-mechanism: 35 (20%) | equal",
        "adjudication: 91 | report, app:pipeline72: 91 | equal",
        "6 / 25 / 4 / 56 | report, app:pipeline72: 6 / 25 / 4 / 56 | equal",
    ):
        assert line in checked


@needs_ramdocs
def test_the_memory_run_in_place_of_the_forced_run_fails_the_check(monkeypatch):
    # The --memory run makes one more call per question (8.4 against 9.4).
    memory = E.ROOT / "runs/ramdocs-pipeline-forced-memory-vllm.jsonl"
    monkeypatch.setattr(E, "RUN", memory)
    assert E.main(["--check"]) == 1


def test_without_ramdocs_it_stops_with_the_download_step(monkeypatch, tmp_path):
    monkeypatch.setattr(E, "DATA", tmp_path / "RAMDocs_test.jsonl")
    with pytest.raises(SystemExit) as stop:
        E.main(["--check"])
    message = str(stop.value.code)
    assert "\n" not in message
    assert f"{tmp_path / 'RAMDocs_test.jsonl'} is missing" in message
    assert "analysis/README.md" in message
