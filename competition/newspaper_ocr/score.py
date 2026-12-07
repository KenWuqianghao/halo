"""Measure character and word error on OCR-corrected lines."""

import unicodedata
from collections.abc import Sequence

UNCHANGED = "<unchanged>"


def normalize(text: str) -> str:
    """Compose Unicode and remove outer whitespace without changing the line's contents."""
    return unicodedata.normalize("NFC", text).strip()


def corrected_line(ocr: str, response: str) -> str:
    """Resolve a standalone no-change response to the OCR line."""
    answer = normalize(response)
    return normalize(ocr) if answer == UNCHANGED else answer


def edit_distance(left: Sequence, right: Sequence) -> int:
    """Count character or token insertions, deletions and substitutions."""
    if left == right:
        return 0
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for row, item in enumerate(left, 1):
        current = [row]
        for column, reference in enumerate(right, 1):
            current.append(min(previous[column] + 1, current[-1] + 1, previous[column - 1] + (item != reference)))
        previous = current
    return previous[-1]


def metrics(rows: list[dict], answers: list[str]) -> dict:
    """Pool error counts before dividing by the reference lengths."""
    char_errors = word_errors = ref_chars = ref_words = exact = clean_total = clean_changed = 0
    for row, answer in zip(rows, answers, strict=True):
        ocr, target = normalize(row["ocr"]), normalize(row["corrected"])
        prediction = normalize(answer)
        target_words = target.split()
        char_errors += edit_distance(prediction, target)
        word_errors += edit_distance(prediction.split(), target_words)
        ref_chars += len(target)
        ref_words += len(target_words)
        exact += prediction == target
        clean_total += ocr == target
        clean_changed += ocr == target and prediction != target
    if not ref_chars or not ref_words:
        raise ValueError("The OCR corpus must have nonempty reference text.")
    return {
        "documents": len(rows),
        "char_errors": char_errors,
        "word_errors": word_errors,
        "reference_characters": ref_chars,
        "reference_words": ref_words,
        "cer": char_errors / ref_chars,
        "wer": word_errors / ref_words,
        "exact": exact,
        "clean_total": clean_total,
        "clean_changed": clean_changed,
    }


def advances(base: dict, adapter: dict, raw_ocr: dict) -> bool:
    """Require at least 10 percent relative character-error reduction and improvement over raw OCR."""
    base_errors, adapter_errors = base["char_errors"], adapter["char_errors"]
    return base_errors > 0 and 10 * adapter_errors <= 9 * base_errors and adapter_errors < raw_ocr["char_errors"]
