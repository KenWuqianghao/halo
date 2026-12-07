"""Check split isolation and edit-distance scoring for newspaper OCR."""

import pytest

from competition.newspaper_ocr.prepare import split_rows
from competition.newspaper_ocr.score import advances, corrected_line, edit_distance, metrics, normalize


def _line(i, ocr, target):
    return {"id": i, "ocr": ocr, "corrected": target}


def test_long_near_match_and_exact_target_are_removed_from_training():
    exact = "Caint Ghaedhilge agus scéalta nua ó Bhaile Átha Cliath inniu."
    other = "Printed for the editor on the west corner of Burke Street late in the evening."
    train = [
        _line("train:0", "Caint Ghaedhilgc agus scéalta nua ó Bhaile Átha Cliath inniu.", exact),
        _line("train:1", other, other),
        _line("train:2", "Some special notes about the sailing of the ship.", "Notes of the ship's sailing."),
    ]
    test = [_line("test:0", exact, exact), _line("test:1", other.replace("late", "lale"), "Different reference.")]
    kept, audit = split_rows(train, test, dev_size=0)
    assert kept["test"] == test
    assert [row["id"] for row in kept["train"]] == ["train:2"]
    assert audit["dropped_against_test"] == ["train:0", "train:1"]


def test_development_rows_remain_disjoint_from_training():
    line = "The newspaper published the account on Tuesday morning."
    rows = [
        _line("train:0", line, line),
        _line("train:1", line.replace("Tuesday", "Tucsday"), line),
        _line("train:2", "A commemorative meeting was held.", "A commemorative meeting was held."),
    ]
    kept, _ = split_rows(rows, [], dev_size=1)
    assert len(kept["dev"]) == 1
    assert not {row["corrected"] for row in kept["dev"]} & {row["corrected"] for row in kept["train"]}


@pytest.mark.parametrize(
    ("source", "target", "expected"),
    [("cat", "cats", 1), ("ab", "ba", 2), ("xyz", "", 3), ("kitten", "sitting", 3)],
)
def test_edit_distance_is_levenshtein(source, target, expected):
    assert edit_distance(source, target) == expected
    assert edit_distance(target, source) == expected


def test_corpus_rate_weights_by_reference_length_and_keeps_clean_regressions():
    rows = [_line("test:0", "aba", "áda"), _line("test:1", "WXYZ", "WXYZ")]
    result = metrics(rows, ["áda", "XY"])
    assert result["documents"] == 2
    assert result["char_errors"] == 2
    assert result["reference_characters"] == 7
    assert result["cer"] == pytest.approx(2 / 7)
    assert result["word_errors"] == 1
    assert result["exact"] == 1
    assert result["clean_total"] == 1
    assert result["clean_changed"] == 1


def test_normalization_composes_accents_and_preserves_internal_formatting():
    assert normalize("  a\u0301  Á\n") == "á  Á"


def test_unchanged_response_copies_the_original_line():
    assert corrected_line(" Ghaedhilge ", "<unchanged>") == "Ghaedhilge"
    assert corrected_line("Ghaedhilge", "  Gaeilge  ") == "Gaeilge"
    assert corrected_line("Ghaedhilge", "text <unchanged>") == "text <unchanged>"


def test_development_gate_needs_both_relative_gain_and_raw_ocr_gain():
    raw = {"char_errors": 96}
    assert advances({"char_errors": 100}, {"char_errors": 90}, raw)
    assert not advances({"char_errors": 100}, {"char_errors": 91}, raw)
    assert not advances({"char_errors": 110}, {"char_errors": 96}, raw)
