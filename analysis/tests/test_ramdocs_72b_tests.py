"""Tests for analysis/ramdocs_72b_tests.py: the paired tests and counts the report
quotes about the four saved Qwen2.5-72B RAMDocs runs."""

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ramdocs_72b_tests as tests72  # noqa: E402

BODY, APPENDIX = "sec:pipeline72", "app:pipeline72"  # Section 6.1 and Appendix L
BOTH = f"{BODY} and {APPENDIX}"
# Where the final report states each value the script checks
WHERE = {
    "answer match, right only for the pipeline / only for MADAM-RAG": BODY,
    "answer match, pipeline vs MADAM-RAG, exact McNemar p": BODY,
    "answer match, right only for the pipeline / only for Plain RAG": BODY,
    "answer match, pipeline vs Plain RAG, exact McNemar p": BODY,
    "strict set, right only for the pipeline / only for MADAM-RAG": APPENDIX,
    "strict set, pipeline vs MADAM-RAG, exact McNemar p": APPENDIX,
    "strict set, pipeline vs MADAM-RAG, Holm-adjusted over the four tests": BOTH,
    "strict set, right only for the pipeline / only for Plain RAG": APPENDIX,
    "strict set, pipeline vs Plain RAG, exact McNemar p": APPENDIX,
    "strict set, pipeline vs Plain RAG, Holm-adjusted over the four tests": BOTH,
    "strict set match %, pipeline / MADAM-RAG / Plain RAG": BOTH,
    "questions without answer match": APPENDIX,
    "of those, missing a gold answer": APPENDIX,
    "of those, listing a labeled wrong answer": BOTH,
    "outputs that differ between the two runs": APPENDIX,
    "adjudications in which the memory tier was tried": APPENDIX,
    "adjudications the memory tier settled": APPENDIX,
    "Plain RAG, over 481 parsed outputs": APPENDIX,
    "MADAM-RAG, over 490 parsed outputs": APPENDIX,
    "questions without / with a misinformation document": APPENDIX,
    "answer match without one, pipeline / MADAM-RAG / Plain RAG": APPENDIX,
    "answer match with one, pipeline / MADAM-RAG / Plain RAG": APPENDIX,
    "first document correct / distractor / misinformation": APPENDIX,
}


def test_holm_adjusts_step_down_in_input_order():
    assert tests72.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert tests72.holm([0.5, 0.6]) == pytest.approx([1.0, 1.0])


def test_check_passes_on_the_saved_runs(capsys):
    assert tests72.main(["--check"]) == 0
    out = capsys.readouterr().out
    assert "MISMATCH" not in out
    for quoted in ("108 / 53", "112 / 48", "1.7e-05", "4.5e-07"):
        assert f"report, sec:pipeline72: {quoted} | equal" in out
    for quoted in ("81 / 54", "0.025", "82 / 53", "0.016"):
        assert f"report, app:pipeline72: {quoted} | equal" in out
    assert "report, sec:pipeline72 and app:pipeline72: 0.031 | equal" in out
    assert "306 | report, app:pipeline72: 306 | equal" in out


def test_each_value_names_where_the_final_report_states_it(capsys):
    # Section 6.1 quotes the answer-match tests, Appendix L the strict-set tests and
    # the counts, and both the strict set scores, the Holm-adjusted p and the 173.
    # The final abstract and conclusion quote no p value of these runs.
    assert tests72.main(["--check"]) == 0
    out = capsys.readouterr().out
    assert dict(re.findall(r"^  (.+?): .+ \| report, (.+?): ", out, re.M)) == WHERE
    assert "abstract" not in out and "sec:results" not in out


def test_answers_per_parsed_output_and_the_memory_tier_equal_the_report(capsys):
    assert tests72.main(["--check"]) == 0
    out = capsys.readouterr().out
    for line in (
        "RAG, over 481 parsed outputs: 1.84 | report, app:pipeline72: 1.84 | equal",
        "RAG, over 490 parsed outputs: 1.67 | report, app:pipeline72: 1.67 | equal",
        "differ between the two runs: 1 | report, app:pipeline72: 1 | equal",
        "the memory tier was tried: 45 | report, app:pipeline72: 45 | equal",
        "the memory tier settled: 0 | report, app:pipeline72: 0 | equal",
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
    assert "257 / 243" not in out.replace("report, app:pipeline72: 257 / 243", "")
    assert "check: 19 equal, 4 skipped, 0 mismatched" in out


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
    assert "memory tier settled: 0 | report, app:pipeline72: 0 | equal" in out
    adjudicated.update(basis="the model's memory")
    tests72.memory(runs, tests72.Report())
    assert "memory tier settled: 1 | report, app:pipeline72: 0 | MISMATCH" in (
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
    assert "RAG, over 25 parsed outputs: 1.84 | report, app:pipeline72: 1.84" in out
    assert "RAG, over 3 parsed outputs: 1.67 | report, app:pipeline72: 1.67" in out
    assert "MISMATCH" not in out
