"""Tests for reports/compare_runs.py, the question-by-question comparison of two
scored runs behind the Qwen2.5-7B calibration gate."""

import csv
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reports"))

import compare_runs as cr  # noqa: E402

FIELDS = ["model", "question_id", "dataset", "method", "answer_match", "strict_set"]
FIELDS += ["labeled_wrong", "failed", "abstained"]


def test_exact_mcnemar():
    assert cr.mcnemar(0, 0) == 1.0
    assert cr.mcnemar(3, 3) == 1.0
    assert math.isclose(cr.mcnemar(0, 5), 2 / 32)
    assert math.isclose(cr.mcnemar(9, 1), 2 * (1 + 10) / 1024)
    assert cr.mcnemar(1, 9) == cr.mcnemar(9, 1)


def test_exact_mcnemar_is_scipys_binomial_test():
    scipy = pytest.importorskip("scipy.stats")
    for b, c in ((4, 17), (30, 41), (0, 1)):
        expected = scipy.binomtest(b, b + c, 0.5).pvalue
        assert math.isclose(cr.mcnemar(b, c), expected, rel_tol=1e-9)


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def row(qid, dataset, method, match, wrong=0):
    values = dict(answer_match=match, strict_set=match, labeled_wrong=wrong)
    values.update(failed=0, abstained=0)
    return dict(model="m", question_id=qid, dataset=dataset, method=method, **values)


def test_compare(tmp_path):
    before = [row(f"q{i}", "RGB", "evidence_map", 1) for i in range(10)]
    after = [dict(r) for r in before]
    after[0].update(answer_match=0, strict_set=0)  # a lost match
    after[1].update(labeled_wrong=1)  # same match, other outcome
    write(tmp_path / "a.csv", before)
    write(tmp_path / "b.csv", list(reversed(after)))
    result = cr.compare(tmp_path / "a.csv", tmp_path / "b.csv")
    [cell] = result["cells"]
    assert (cell["dataset"], cell["method"], cell["n"]) == ("RGB", "evidence_map", 10)
    assert (cell["answer_match_a"], cell["answer_match_b"]) == (10, 9)
    assert (cell["only_a"], cell["only_b"]) == (1, 0)
    assert cell["agreement"] == 8 and cell["mcnemar_p"] == 1.0
    assert result["agreement"] == 0.8 and result["gate"]["passed"] is False
    write(tmp_path / "c.csv", before[:9])
    with pytest.raises(ValueError, match="same questions"):
        cr.compare(tmp_path / "a.csv", tmp_path / "c.csv")
