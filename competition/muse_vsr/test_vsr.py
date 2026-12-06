"""Checks on split assignment and VSR label scoring."""

from competition.muse_vsr.evaluate import summarize
from competition.muse_vsr.prepare import freeze


def test_held_out_photos_take_priority_over_training():
    photos = {
        "test.jpg": {"sha256": "heldout", "dhash": 0b00000101},
        "train.jpg": {"sha256": "train-copy", "dhash": 0b00000111},
        "different.jpg": {"sha256": "different", "dhash": (1 << 63) - 1},
    }
    rows = {
        "test": [{"id": "t1", "image": "test.jpg"}],
        "dev": [{"id": "d1", "image": "test.jpg"}],
        "train": [{"id": "a1", "image": "train.jpg"}, {"id": "a2", "image": "different.jpg"}],
    }
    kept, removed = freeze(rows, photos)
    assert [row["id"] for row in kept["test"]] == ["t1"]
    assert not kept["dev"]
    assert [row["id"] for row in kept["train"]] == ["a2"]
    assert [(row["id"], row["overlap"]) for row in removed] == [("d1", "test.jpg"), ("a1", "test.jpg")]


def test_balanced_accuracy_penalizes_majority_only_predictions():
    metrics = summarize([{"label": 0, "prediction": 0}] * 3 + [{"label": 1, "prediction": 0}])
    assert metrics["accuracy"] == 0.75
    assert metrics["balanced_accuracy"] == 0.5
    assert metrics["recall"] == {"False": 1.0, "True": 0.0}
