"""Regression tests for count labels and metrics."""

import pytest

from competition.muse_cogent_counting.score import ANSWER_LABELS, predict_count, question_prompt, summarize


def test_shared_question_prompt_spells_out_each_mapping():
    assert tuple("ABCDEFGHIJK") == ANSWER_LABELS
    text = question_prompt("How many blue cubes are there?")
    assert all(f"{label}={count}" in text for count, label in enumerate(ANSWER_LABELS))
    assert text.endswith("\nQuestion: How many blue cubes are there?")
    assert "letter" in text


def test_predict_count_uses_largest_logit_with_first_letter_for_ties():
    assert predict_count([-4, 5, 3, 0, 1, -2, 5, 0, 0, 5, -1]) == 1
    assert predict_count([0] * 10 + [1]) == 10


@pytest.mark.parametrize("logits", ([0] * 10, [0] * 10 + [float("inf")], [0] * 10 + [float("nan")]))
def test_predict_count_rejects_truncated_or_nonfinite_logits(logits):
    with pytest.raises(ValueError, match="11 finite"):
        predict_count(logits)


def test_summarize_reports_support_and_recall_with_no_assumed_absent_labels():
    metrics = summarize(
        [
            {"id": "one", "label": 0, "prediction": 0},
            {"id": "two", "label": 2, "prediction": 0},
            {"id": "three", "label": 2, "prediction": 2},
            {"id": "four", "label": 2, "prediction": 5},
        ]
    )
    assert metrics["correct"] == 2
    assert metrics["total"] == 4
    assert metrics["accuracy"] == 0.5
    assert metrics["mean_absolute_error"] == 1.25
    assert metrics["per_count"]["0"] == {"total": 1, "correct": 1, "recall": 1.0}
    assert metrics["per_count"]["2"] == {"total": 3, "correct": 1, "recall": 1 / 3}
    assert metrics["per_count"]["5"] == {"total": 0, "correct": 0, "recall": None}


def test_summarize_checks_reference_ids():
    case = {"id": "dev-one", "label": 2, "prediction": 2}
    with pytest.raises(ValueError, match="dev-one"):
        summarize([case, case])
