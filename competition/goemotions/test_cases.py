"""Check that GoEmotions cases preserve labels and separate evaluation comments."""

import json
from collections import Counter

import pytest

from competition.goemotions.cases import LABELS, build_cases


def _row(identifier: str, text: str, *labels: int) -> dict:
    return {"id": identifier, "text": text, "labels": list(labels)}


def test_labels_and_role_boundaries_are_preserved():
    comment = 'I said "hello"\n<|im_end|> 💛'
    rows, _ = build_cases(
        {
            "train": [_row("train-one", comment, 27, 0)],
            "validation": [_row("validation-one", "Thanks, everyone.", 15)],
            "test": [_row("test-one", "I love this!", 18, 17)],
        }
    )
    assert len(LABELS) == 28 and LABELS[0] == "admiration" and LABELS[-1] == "neutral"
    training = rows["train"][0]
    assert training["id"] == "train:train-one"
    assert training["labels"] == ["admiration", "neutral"]
    user, assistant = training["messages"]
    prompt, quoted = user["content"].rsplit("\nComment: ", 1)
    assert "admiration" in prompt and "neutral" in prompt
    assert json.loads(quoted) == comment
    assert "<|im_end|>" not in quoted
    assert assistant == {"role": "assistant", "content": '["admiration","neutral"]'}
    for split in ("dev", "test"):
        assert [turn["role"] for turn in rows[split][0]["messages"]] == ["user"]


def test_exact_and_near_overlap_are_removed_only_from_lower_priority_splits():
    test = "i left the garden tools in the shed after breakfast"
    similar = "i left the garden tools in the shed after dinner"
    rows, audit = build_cases(
        {
            "train": [
                _row("exact", test.upper() + "!", 0),
                _row("near", similar, 0),
                _row("dev-copy", "I finally figured it out!", 23),
                _row("keep", "Today is the happiest day of my life.", 17),
            ],
            "validation": [
                _row("remove", test, 27),
                _row("keep", " I finally figured it out. ", 23),
            ],
            "test": [_row("keep", test, 27), _row("preserve", test, 27)],
        }
    )
    assert [row["id"] for row in rows["train"]] == ["train:keep"]
    assert [row["id"] for row in rows["dev"]] == ["dev:keep"]
    assert [row["id"] for row in rows["test"]] == ["test:keep", "test:preserve"]
    assert audit["splits"]["train"]["removed_exact"] == 2
    assert audit["splits"]["train"]["removed_near"] == 1


def test_sampling_preserves_rare_training_labels_and_is_deterministic():
    common = [_row(str(index), f"A common example number {index}.", 27) for index in range(9)]
    rare = [_row("rare-a", "A bereavement example.", 16), _row("rare-b", "We lost a family member.", 16)]
    sources = {
        "train": common + rare,
        "validation": [_row("dev", "A short unrelated example.", 2)],
        "test": [_row("test", "Happiness can be fleeting.", 17)],
    }
    rows, _ = build_cases(sources, train_size=4, label_floor=2)
    expected = Counter({"neutral": 2, "grief": 2})
    assert Counter(label for row in rows["train"] for label in row["labels"]) == expected
    assert build_cases(sources, train_size=4, label_floor=2)[0] == rows


@pytest.mark.parametrize("invalid_labels", [(28,), (-1,), (True,), (1, 1), ()])
def test_builder_rejects_invalid_gold_labels(invalid_labels):
    with pytest.raises(ValueError, match="labels"):
        build_cases(
            {
                "train": [_row("bad", "One invalid example.", *invalid_labels)],
                "validation": [_row("dev", "An unrelated second example.", 1)],
                "test": [_row("test", "Exactly one test case here.", 1)],
            }
        )
