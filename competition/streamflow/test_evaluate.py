import json

import pytest

from competition.streamflow.evaluate import _paired_delta, build_prompt, score_response, summarize_results

PEAK = {"status": "answered", "answer": {"peak_date": "2026-04-09"}, "evidence_dates": ["2026-04-09"]}
INTERVAL = {
    "status": "answered",
    "answer": {"start_date": "2026-04-09", "end_date": "2026-04-10", "duration_days": 2},
    "evidence_dates": ["2026-04-09", "2026-04-10"],
}
ABSTAIN = {"status": "abstain", "answer": None, "evidence_dates": []}


def test_muse_reasoning_segment_cannot_supply_the_answer():
    target = json.dumps(PEAK)
    reasoning = f" to=self<|message|>{target}<|eom|>"
    assert score_response("peak_date", PEAK, reasoning).error == "parse_error"

    text = f"{reasoning}<|start|>assistant to=user<|message|>{json.dumps(ABSTAIN)}<|eot|>"
    result = score_response("peak_date", PEAK, text)
    assert result.error == "wrong_status"
    assert not result.joint_correct


def test_ordered_evidence_required_even_with_correct_interval_answer():
    response = {**INTERVAL, "evidence_dates": list(reversed(INTERVAL["evidence_dates"]))}
    result = score_response("longest_interval", INTERVAL, json.dumps(response))
    assert result.answer_correct
    assert not result.evidence_correct
    assert not result.joint_correct
    assert result.error == "wrong_evidence"


@pytest.mark.parametrize("bad_value", [1, "true", None])
def test_boolean_answer_requires_a_real_json_boolean(bad_value):
    target = {"status": "answered", "answer": {"above": True}, "evidence_dates": ["2026-04-09"]}
    response = {**target, "answer": {"above": bad_value}}
    assert score_response("above_threshold", target, json.dumps(response)).error == "schema_error"


@pytest.mark.parametrize(
    ("text", "error"),
    [
        (f"```json\n{json.dumps(PEAK)}\n```", None),
        (f" to=user<|message|>{json.dumps(PEAK)}<|end_of_text|>", None),
        (f"I think {json.dumps(PEAK)}", "parse_error"),
        (f"{json.dumps(PEAK)}\n{json.dumps(PEAK)}", "parse_error"),
        ('{"status":"answered","status":"abstain","answer":null,"evidence_dates":[]}', "parse_error"),
        ('{"status":"answered","answer":{"above":1e1000},"evidence_dates":[]}', "parse_error"),
    ],
)
def test_response_requires_one_unambiguous_json_value(text, error):
    result = score_response("peak_date", PEAK, text)
    assert result.error == error
    assert result.joint_correct is (error is None)


def test_abstention_metrics_separate_assertions_from_format_errors():
    trials = [
        score_response("peak_date", ABSTAIN, json.dumps(PEAK)),
        score_response("peak_date", ABSTAIN, "No JSON."),
        score_response("peak_date", ABSTAIN, json.dumps(ABSTAIN)),
    ]
    metrics = summarize_results([("peak_date", trial) for trial in trials])["overall"]
    assert metrics["joint_accuracy"] == pytest.approx(1 / 3)
    assert metrics["hallucination_rate_on_abstain"] == pytest.approx(1 / 3)
    assert metrics["failure_rate_on_abstain"] == pytest.approx(2 / 3)
    assert metrics["errors"] == {"parse_error": 1, "wrong_status": 1}


def test_prompt_passes_only_the_user_turn_with_the_image_before_text():
    messages = [{"role": "user", "content": "Read the chart."}, {"role": "assistant", "content": "Hidden target"}]
    assert build_prompt(messages) == [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Read the chart."}]}
    ]


def test_paired_accuracy_bootstrap_keeps_each_cases_seeds_together():
    cases = [
        {"trials": [{"base": {"joint_correct": False}, "adapter": {"joint_correct": True}}] * 5},
        {"trials": [{"base": {"joint_correct": True}, "adapter": {"joint_correct": True}}] * 5},
    ]
    assert _paired_delta(cases) == {"joint_accuracy_delta": 0.5, "paired_case_bootstrap_ci95": [0, 1]}
