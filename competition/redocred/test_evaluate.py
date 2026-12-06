"""Deterministic regression cases for Re-DocRED parsing and exact triple metrics."""

import json

import pytest

from competition.redocred.evaluate import (
    Case,
    load_cases,
    parse_args,
    parse_harmony_final,
    parse_triples,
    score_completion,
    split_completion,
    summarize,
)

CATALOG = frozenset({"P17", "P31"})


@pytest.mark.parametrize("text", ['[[0, "P17", 1]]', ' \n```json\n[[0,"P17",1]]\n``` \n'])
def test_accepts_one_array_or_a_complete_json_fence(text):
    assert parse_triples(text, entity_count=2, relation_ids=CATALOG) == [(0, "P17", 1)]


@pytest.mark.parametrize(
    "text",
    [
        'Answer: [[0,"P17",1]]',
        '```json\n[[0,"P17",1]]',
        '```json\n[[0,"P17",1]]\n```\nDone',
        '```python\n[[0,"P17",1]]\n```',
        "```json\n[]\n```\n```json\n[]\n```",
        '[[0,"P17",1],]',
        '[[0,"P17",1]] []',
        '[[0,"P17",1],[0,"P17",1]]',
        '[[true,"P17",1]]',
        '[[0,"P17",1.0]]',
        '[[0,"P17",NaN]]',
        '[["0","P17",1]]',
        '[[-1,"P17",1]]',
        '[[0,"P17",2]]',
        '[[0,"P17 ",1]]',
        '[[0,"P18",1]]',
        '[[0,"P17",1,"evidence"]]',
        '{"triples":[[0,"P17",1]]}',
    ],
)
def test_malformed_output_cannot_earn_partial_credit(text):
    assert parse_triples(text, entity_count=2, relation_ids=CATALOG) is None


def test_harmony_uses_only_the_terminated_final_message():
    response = (
        '<|channel|>analysis<|message|>Maybe [[1,"P31",0]].'
        '<|end|><|start|>assistant<|channel|>final<|message|> [[0,"P17",1]]\n<|return|>'
    )
    assert parse_harmony_final(response) == ' [[0,"P17",1]]\n'
    assert parse_harmony_final(response, truncated=True) is None


@pytest.mark.parametrize(
    "response",
    [
        '[[0,"P17",1]]<|return|>',
        '<|channel|>analysis<|message|>[[0,"P17",1]]<|return|>',
        '<|channel|>final<|message|>[[0,"P17",1]]',
        '<|channel|>final<|message|>[[0,"P17",1]]<|call|>',
        "<|channel|>final<|message|>[]<|return|>extra text",
        "<|channel|>final<|message|>[]<|end|><|start|>assistant<|channel|>final<|message|>[]<|return|>",
    ],
)
def test_rejects_missing_final_or_wrong_stop(response):
    assert parse_harmony_final(response) is None


def test_split_completion_drops_padding_but_keeps_the_first_native_stop():
    stops = {199999, 200002, 200012}
    assert split_completion([5, 200002, 199999], stops) == ([5, 200002], False)
    assert split_completion([5, 200012, 199999], stops) == ([5, 200012], False)
    assert split_completion([5], stops) == ([5], True)


def test_micro_metrics_include_empty_gold_and_invalid_responses():
    directed = (0, "P17", 1)
    cross = (1, "P31", 0)
    cases = [
        Case("one", [], 2, CATALOG, (directed, cross), (cross,)),
        Case("empty", [], 2, CATALOG, (), ()),
        Case("truncated", [], 2, CATALOG, (cross,), (cross,)),
    ]
    results = [
        score_completion('<|channel|>final<|message|>[[0,"P17",1],[1,"P17",0]]<|return|>', cases[0]),
        score_completion('<|channel|>final<|message|>[[0,"P17",1]]<|return|>', cases[1]),
        score_completion('<|channel|>final<|message|>[[1,"P31",0]]', cases[2], truncated=True),
    ]
    metrics = summarize(results, CATALOG)
    assert metrics["micro_precision"] == pytest.approx(1 / 3)
    assert metrics["micro_recall"] == pytest.approx(1 / 3)
    assert metrics["micro_f1"] == pytest.approx(1 / 3)
    assert metrics["valid"] == 2 and metrics["truncated"] == 1
    assert metrics["cross_sentence"] == {"matched": 0, "gold": 2, "recall": 0.0}
    assert metrics["by_relation"]["P31"]["gold"] == 2
    assert metrics["by_relation"]["P31"]["predicted"] == 0


def test_empty_array_is_valid_for_an_empty_gold_document():
    case = Case("one", [], 1, CATALOG, (), ())
    result = score_completion("<|channel|>final<|message|>[]<|return|>", case)
    assert result["valid"] and result["exact"] and result["prediction"] == []


def test_gold_stays_out_of_messages_and_cross_sentence_is_a_subset(tmp_path):
    path = tmp_path / "eval.jsonl"
    messages = [{"role": "system", "content": "Extract relations."}, {"role": "user", "content": "Two entities."}]
    row = {
        "id": "one",
        "messages": messages,
        "entity_count": 2,
        "relation_ids": ["P17", "P31"],
        "gold": [[0, "P17", 1]],
        "cross_sentence_gold": [],
    }
    path.write_text(json.dumps(row), encoding="utf-8")
    (case,) = load_cases(path)
    assert case.messages == messages
    assert case.gold == ((0, "P17", 1),)
    row["cross_sentence_gold"] = [[0, "P31", 1]]
    path.write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError, match="subset"):
        load_cases(path)


def test_cli_uses_fixed_comparison_defaults():
    paths = ["--input", "data.jsonl", "--output", "reports"]
    dev = parse_args(paths)
    assert (dev.seeds, dev.temperature, dev.batch_size, dev.max_new_tokens) == ((42,), 0.0, 4, 1536)
    final = parse_args([*paths, "--seeds", "42,43,44", "--adapter", "org/weights"])
    assert final.seeds == (42, 43, 44) and final.adapter == ["org/weights"]
