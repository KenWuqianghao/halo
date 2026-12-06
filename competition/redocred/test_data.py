"""Test relation validation, matched prompts, and frozen split filtering."""

import json
from copy import deepcopy

import pytest

from competition.redocred.data import build_record, parse_document, prepare_splits, select_dev_screen


def _raw(title, *, text=None, relation="P17"):
    return {
        "title": title,
        "sents": [text or ["Aster", "is", "a", "place", "."], ["Italy", "appears", "here", "."]],
        "vertexSet": [
            [{"name": "Aster", "pos": [0, 1], "sent_id": 0, "type": "LOC"}],
            [{"name": "Italy", "pos": [0, 1], "sent_id": 1, "type": "LOC"}],
            [{"name": "place", "pos": [3, 4], "sent_id": 0, "type": "MISC"}],
        ],
        "labels": [
            {"h": 0, "t": 1, "r": relation, "evidence": [0, 1]},
            {"h": 2, "t": 0, "r": "P31", "evidence": [0]},
        ],
    }


def test_records_keep_only_selected_directed_edges_and_literal_model_input():
    raw = _raw("Aster")
    document = parse_document(raw)
    ontology = {"P17": "country", "P31": "instance of"}
    evaluation = build_record(document, ontology, training=False)
    training = build_record(document, ontology, training=True)
    assert evaluation["gold"] == [[0, "P17", 1], [2, "P31", 0]]
    assert evaluation["cross_sentence_gold"] == [[0, "P17", 1]]
    assert training["messages"][:2] == evaluation["messages"]
    assert [turn["role"] for turn in evaluation["messages"]] == ["system", "user"]
    assert json.loads(training["messages"][2]["content"]) == evaluation["gold"]
    assert training["reasoning_effort"] == "low"
    assert set(training) == {"messages", "reasoning_effort"}
    assert set(evaluation) == {"id", "messages", "gold", "cross_sentence_gold", "entity_count", "relation_ids"}
    assert build_record(document, {"P31": "instance of"}, training=False)["cross_sentence_gold"] == []


@pytest.mark.parametrize("bad_head", [-1, 3, True, "0"])
def test_out_of_range_and_non_integer_entity_ids_are_rejected(bad_head):
    raw = _raw("Aster")
    raw["labels"][0]["h"] = bad_head
    with pytest.raises(ValueError, match="entity index"):
        parse_document(raw)


def test_invalid_mention_and_evidence_indices_are_rejected():
    raw = _raw("Aster")
    malformed = deepcopy(raw)
    malformed["vertexSet"][0][0]["pos"] = [0, 99]
    with pytest.raises(ValueError, match="mention span"):
        parse_document(malformed)
    raw["labels"][0]["evidence"] = [2]
    with pytest.raises(ValueError, match="evidence index"):
        parse_document(raw)


def test_lower_priority_copies_are_removed_before_selecting_train_relations():
    test_words = [f"word{index}" for index in range(80)]
    near_words = list(test_words)
    near_words[34] = "altered"
    sources = {
        "train": [
            _raw(" Aster test ", text=["Different", "contents", "in", "train", "."], relation="P999"),
            _raw("Close text", text=near_words, relation="P999"),
            _raw("Kept train", text=["Distinct", "training", "evidence", "here", "."]),
        ],
        "dev": [
            _raw("Renamed test", text=test_words, relation="P999"),
            _raw("Kept dev", text=["Unrelated", "development", "evidence", "here", "."], relation="P999"),
        ],
        "test": [_raw("Aster test", text=test_words, relation="P999")],
    }
    ontology = {"P999": "other", "P17": "country", "P31": "instance of"}
    outputs, summary = prepare_splits(sources, ontology, relation_count=1)
    assert [entry["id"] for entry in outputs["test"]] == ["Aster test"]
    assert [entry["id"] for entry in outputs["dev"]] == ["Kept dev"]
    assert len(outputs["train"]) == 1
    assert summary["relation_ids"] == ["P17"]
    assert {row["reason"] for row in summary["exclusions"]} == {"title", "exact_text", "near_text"}
    assert all(not any(values.values()) for values in summary["output_overlaps"].values())


def test_dev_screen_is_fixed_independent_of_input_order():
    rows = [{"id": str(index)} for index in range(6)]
    result = select_dev_screen(rows, size=3)
    assert result == select_dev_screen(list(reversed(rows)), size=3)
    assert len({row["id"] for row in result}) == 3
