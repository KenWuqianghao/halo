import json

import pytest

from competition.goemotions.score import load_cases, parse_labels, score_predictions


def _case(case_id, labels):
    return {
        "id": case_id,
        "messages": [{"role": "user", "content": "Classify this comment."}],
        "labels": labels,
    }


@pytest.mark.parametrize(
    "response",
    ('["joy", "relief"]', '\n```json\n["joy","relief"]\n```\n', '```\n["relief","joy"]\n```'),
)
def test_complete_arrays_and_fences_are_valid(response):
    assert parse_labels(response) == {"joy", "relief"}


@pytest.mark.parametrize(
    "response",
    (
        'labels: ["joy"]',
        '```json\n["joy"]\n```\nComment.',
        '```json\n["joy"]',
        '```xml\n["joy"]\n```',
        '["joy"] ["relief"]',
        '["joy", "joy"]',
        '["joy","unknown"]',
        '["Joy"]',
        '["joy",null]',
        '["joy",{"tag":"relief"}]',
        '{"labels":["joy"]}',
        '"joy"',
        "null",
        "",
    ),
)
def test_invalid_output_is_distinct_from_empty_array(response):
    assert parse_labels(response) is None
    assert parse_labels("[]") == set()


def test_scores_use_sets_and_penalize_invalid_json():
    rows = [_case("a", ["neutral"]), _case("b", ["fear", "joy"]), _case("c", ["relief", "joy"])]
    scores, neutral, predictions = score_predictions(rows, ['["neutral"]', '["joy","relief"]', '["joy","fake"]'])

    assert scores["micro_f1"] == 0.5
    assert scores["macro_f1"] == pytest.approx((1 + 2 / 3) / 28)
    assert scores["exact_set_accuracy"] == 1 / 3
    assert scores["json_validity"] == 2 / 3
    assert scores["per_label"]["joy"] == {"tp": 1, "fp": 0, "fn": 1, "f1": 2 / 3}
    assert scores["per_label"]["fear"] == {"tp": 0, "fp": 0, "fn": 1, "f1": 0.0}
    assert scores["per_label"]["relief"] == {"tp": 0, "fp": 1, "fn": 1, "f1": 0.0}
    assert neutral["per_label"]["neutral"] == {"tp": 1, "fp": 2, "fn": 0, "f1": 0.5}
    assert neutral["micro_f1"] == 0.25
    assert predictions[-1] == {"id": "c", "response": '["joy","fake"]', "labels": [], "json_valid": False}


def test_exact_set_ignores_label_order():
    metrics, _, _ = score_predictions([_case("a", ["relief", "joy"])], ['["joy","relief"]'])

    assert metrics["exact_set_accuracy"] == 1.0


def test_case_loader_hashes_data_and_canonical_references(tmp_path):
    path = tmp_path / "dev.jsonl"
    path.write_text(json.dumps(_case("a", ["joy", "fear"])) + "\n", encoding="utf-8")
    _, data_hash, reference_hash = load_cases(path, "dev")
    path.write_text(json.dumps(_case("a", ["fear", "joy"]), separators=(",", ":")) + "\n", encoding="utf-8")
    _, reordered_data, reordered_reference = load_cases(path, "dev")
    path.write_text(json.dumps(_case("a", ["joy", "relief"])) + "\n", encoding="utf-8")
    _, _, changed_reference = load_cases(path, "dev")

    assert data_hash != reordered_data
    assert reference_hash == reordered_reference
    assert reference_hash != changed_reference


@pytest.mark.parametrize(
    "changes",
    [{"labels": []}, {"labels": ["joy", "typo"]}, {"messages": []}, {"split": "test"}, {"id": "test:source-id"}],
)
def test_case_loader_rejects_malformed_references(tmp_path, changes):
    path = tmp_path / "dev.jsonl"
    path.write_text(json.dumps(_case("a", ["joy"]) | changes) + "\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_cases(path, "dev")


def test_case_loader_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "dev.jsonl"
    path.write_text((json.dumps(_case("a", ["joy"])) + "\n") * 2, encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate"):
        load_cases(path, "dev")
