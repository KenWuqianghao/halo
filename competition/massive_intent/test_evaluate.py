"""Regression cases for exact MASSIVE intent and slot scoring."""

import json

import pytest

from competition.massive_intent.data import SYSTEM_PROMPT
from competition.massive_intent.evaluate import (
    _breakdowns,
    load_cases,
    parse_prediction,
    score_answer,
    split_completion,
    summarize,
)


def test_json_order_does_not_change_joint_score():
    response = ' { "slots": [{"value": "Kendrick Lamar", "name": "artist_name"}], "intent": "play_music" }\n'
    answer = {"intent": "play_music", "slots": [{"name": "artist_name", "value": "Kendrick Lamar"}]}
    result = score_answer(response, answer, utterance="play Kendrick Lamar")
    assert result["joint_correct"] and result["intent_correct"] and result["valid"]
    assert result["response"] == response


def test_slot_order_is_ignored_and_repeated_slots_count():
    response = (
        '{"intent":"play_music","slots":[{"name":"song_name","value":"One"},{"name":"artist_name","value":"U2"}]}'
    )
    answer = {
        "intent": "play_music",
        "slots": [
            {"name": "artist_name", "value": "U2"},
            {"name": "song_name", "value": "One"},
            {"name": "artist_name", "value": "U2"},
        ],
    }
    result = score_answer(response, answer, utterance="play One by U2, U2")
    assert result["intent_correct"] and not result["joint_correct"]
    assert result["slot_true_positive"] == 2
    assert result["slot_expected"] == 3
    assert result["slot_predicted"] == 2
    assert score_answer(response, {**answer, "slots": answer["slots"][:2]}, utterance="play One by U2")[
        "joint_correct"
    ]


def test_literal_values_and_slot_names_are_case_sensitive():
    response = '{"intent":"play_music","slots":[{"name":"artist_name","value":"Beyoncé"}]}'
    answer = {"intent": "play_music", "slots": [{"name": "artist_name", "value": "beyoncé"}]}
    result = score_answer(response, answer, utterance="play beyoncé")
    assert result["valid"] and result["intent_correct"]
    assert not result["joint_correct"]
    assert result["slot_true_positive"] == 0


@pytest.mark.parametrize(
    "response",
    [
        '{"intent":"play_music","intent":"play_music","slots":[]}',
        '{"intent":"play_music","slots":[{"name":"song_name","value":"One","value":"One"}]}',
        '```json\n{"intent":"play_music","slots":[]}\n```',
        'The answer is {"intent":"play_music","slots":[]}',
        '{"intent":"play_music","slots":[]} {"intent":"play_music","slots":[]}',
        '{"intent":"play_music","slots":[],"reason":"obvious"}',
        '{"intent":"play_music","slots":[{"name":"song_name","value":"One","start":5}]}',
        '{"intent":"play_music","slots":{"song_name":"One"}}',
        '{"intent":"play_music","slots":[{"name":"song_name","value":5}]}',
        '{"intent":"play_music","slots":[{"name":"song_name","value":NaN}]}',
        '{"intent":"play_music","slots":[{"name":"song_name","value":" "}]}',
        '{"intent":"","slots":[]}',
        '{"intent":"play_music","slots":[',
    ],
)
def test_malformed_json_is_rejected(response):
    assert parse_prediction(response) is None


def test_scoring_accepts_one_json_fence_and_tracks_raw_format_separately():
    answer = {"intent": "play_music", "slots": []}
    response = "```json\n" + json.dumps(answer) + "\n```"
    result = score_answer(response, answer, utterance="play music")

    assert result["joint_correct"] and result["valid"] and not result["raw_json_valid"]
    assert not score_answer("Answer:\n" + response, answer, utterance="play music")["valid"]
    assert not score_answer(response + "\n" + response, answer, utterance="play music")["valid"]
    assert not score_answer(response, answer, utterance="play music", truncated=True)["valid"]


def test_truncation_disqualifies_a_complete_looking_answer():
    response = '{"intent":"play_music","slots":[]}'
    result = score_answer(response, {"intent": "play_music", "slots": []}, utterance="play music", truncated=True)
    assert result["prediction"] is None and result["truncated"]
    assert not result["valid"] and not result["joint_correct"]


def test_split_completion_removes_eos_and_batch_padding():
    assert split_completion([50, 90, 2, 11, 11], {2}) == ([50, 90], False)
    assert split_completion([50, 90], {2}) == ([50, 90], True)


def test_metrics_include_invalid_predictions_and_correct_empty_slot_sets():
    gold_music = {"intent": "play_music", "slots": [{"name": "song_name", "value": "One"}]}
    gold_mute = {"intent": "audio_volume_mute", "slots": []}
    results = [
        score_answer(
            '{"intent":"play_music","slots":[{"name":"song_name","value":"One"}]}', gold_music, utterance="play One"
        ),
        score_answer(
            '{"intent":"play_music","slots":[{"name":"song_name","value":"Two"}]}', gold_mute, utterance="mute"
        ),
        score_answer('{"intent":"audio_volume_mute","slots":[]}', gold_mute, utterance="mute now"),
        score_answer("invalid", gold_music, utterance="One please"),
    ]
    metrics = summarize(results)
    assert metrics["count"] == 4 and metrics["valid"] == 3
    assert metrics["joint_exact_match"] == 0.5
    assert metrics["intent_accuracy"] == 0.5
    assert metrics["intent_macro_f1"] == pytest.approx((0.5 + 2 / 3) / 2)
    assert metrics["slot_micro_precision"] == 0.5
    assert metrics["slot_micro_recall"] == 0.5
    assert metrics["slot_micro_f1"] == 0.5
    assert metrics["grounded_valid"] == 2


def test_grounding_requires_nonoverlapping_occurrences_of_a_repeated_literal():
    answer = {
        "intent": "play_music",
        "slots": [{"name": "song_name", "value": "haha"}, {"name": "song_name", "value": "haha"}],
    }
    response = json.dumps(answer)
    assert not score_answer(response, answer, utterance="play hahaha")["grounded_valid"]
    assert score_answer(response, answer, utterance="play haha, haha")["grounded_valid"]


def test_catalog_has_support_even_when_a_label_is_absent_from_a_split():
    score = score_answer(
        '{"intent":"audio_volume_other","slots":[]}',
        {"intent": "audio_volume_mute", "slots": []},
        utterance="mute",
    )
    buckets = _breakdowns([{"scenario": "audio", **score}])
    absent = buckets["by_intent"]["audio_volume_other"]
    assert absent["count"] == 0 and absent["predicted"] == 1 and absent["f1"] is None
    assert buckets["by_scenario"]["audio"]["count"] == 1


def test_load_cases_checks_fixed_prompt_and_keeps_gold_out_of_messages(tmp_path):
    path = tmp_path / "dev.jsonl"
    record = {
        "id": "case-1",
        "scenario": "play",
        "intent": "play_music",
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "play a song"}],
        "answer": {"intent": "play_music", "slots": []},
    }
    path.write_text(json.dumps(record), encoding="utf-8")
    (case,) = load_cases(path)
    assert case.id == "case-1" and case.messages == record["messages"]
    record["messages"][0]["content"] = "alter the fixed task"
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="fixed system prompt"):
        load_cases(path)
