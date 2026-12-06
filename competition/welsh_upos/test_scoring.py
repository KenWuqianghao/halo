import json

import pytest

from competition.welsh_upos.score import load_cases, score_predictions


def _case(case_id="welsh-1", *, tags=("NOUN", "VERB", "PUNCT"), unseen=(False, True, False)):
    tokens = ["Bardd", "canodd", "."]
    return {
        "id": case_id,
        "split": "dev",
        "messages": [{"role": "user", "content": "Assign the tags: Bardd canodd ."}],
        "tokens": tokens,
        "tags": list(tags),
        "lookup": ["NOUN", "NOUN", "PUNCT"],
        "unseen": list(unseen),
    }


def test_aligned_predictions_score_positions_and_sentences():
    rows = [_case(), _case("welsh-2")]
    model, lookup = score_predictions(rows, ["NOUN\tVERB  PUNCT\n", "PROPN VERB PUNCT"])

    assert model["token_correct"] == 5
    assert model["token_accuracy"] == 5 / 6
    assert model["sentence_accuracy"] == 0.5
    assert model["alignment_rate"] == 1.0
    assert model["known_token_accuracy"] == 0.75
    assert model["unseen_token_accuracy"] == 1.0
    assert lookup["token_correct"] == 4
    assert lookup["unseen_token_accuracy"] == 0.0


@pytest.mark.parametrize("response", ["NOUN VERB", "noun VERB PUNCT", "NOUN VERB XX", "NOUN VERB PUNCT X", ""])
def test_unaligned_predictions_count_every_token_as_wrong(response):
    model, _ = score_predictions([_case()], [response])

    assert model["token_correct"] == 0
    assert model["token_total"] == 3
    assert model["sentence_correct"] == 0
    assert model["alignment_rate"] == 0.0
    assert model["known_token_total"] == 2
    assert model["unseen_token_total"] == 1


def test_missing_stratum_has_no_accuracy():
    model, _ = score_predictions([_case(unseen=(False, False, False))], ["NOUN VERB PUNCT"])

    assert model["unseen_token_total"] == 0
    assert model["unseen_token_accuracy"] is None


def test_reference_digest_tracks_gold_labels_and_ignores_json_whitespace(tmp_path):
    path = tmp_path / "dev.jsonl"
    original = _case()
    path.write_text(json.dumps(original) + "\n", encoding="utf-8")
    _, first_file, first_reference = load_cases(path, "dev")
    path.write_text(json.dumps(original, separators=(",", ":")) + "\n", encoding="utf-8")
    _, second_file, second_reference = load_cases(path, "dev")

    assert first_file != second_file
    assert first_reference == second_reference

    path.write_text(json.dumps(_case(tags=("PROPN", "VERB", "PUNCT"))) + "\n", encoding="utf-8")
    _, _, changed_reference = load_cases(path, "dev")
    assert first_reference != changed_reference


@pytest.mark.parametrize(
    "changes", [{"split": "test"}, {"unseen": [True]}, {"lookup": ["NOUN", "UNK", "PUNCT"]}, {"messages": []}]
)
def test_invalid_cases_fail_before_generation(tmp_path, changes):
    path = tmp_path / "dev.jsonl"
    path.write_text(json.dumps(_case() | changes) + "\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_cases(path, "dev")


def test_duplicate_case_ids_are_rejected(tmp_path):
    path = tmp_path / "dev.jsonl"
    path.write_text((json.dumps(_case()) + "\n") * 2, encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate"):
        load_cases(path, "dev")


def test_sparse_corrections_change_only_named_indices_and_validate_the_rest():
    case = {
        "tags": ["ADP", "VERB", "NOUN"],
        "lookup": ["ADP", "NOUN", "NOUN"],
        "unseen": [False, False, True],
        "answer_format": "corrections",
    }
    scores, lookup = score_predictions([case], ["2=VERB"])
    assert scores["token_correct"] == 3 and scores["aligned_sentences"] == 1
    assert scores["lookup_fallback"]["token_correct"] == 3
    malformed, _ = score_predictions([case], ["2=VERB 2=NOUN"])
    assert malformed["token_correct"] == 0 and malformed["aligned_sentences"] == 0
    assert malformed["lookup_fallback"]["token_correct"] == lookup["token_correct"] == 2
    nothing, _ = score_predictions([case], ["NONE"])
    assert nothing["token_correct"] == 2 and nothing["aligned_sentences"] == 1
