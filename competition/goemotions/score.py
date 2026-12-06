"""Read frozen GoEmotions cases and score exact label sets."""

import hashlib
import json
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from competition.goemotions.cases import LABELS

_ALLOWED_LABELS = frozenset(LABELS)
_JSON_FENCE = re.compile(r"```(?:json)?[^\S\r\n]*\r?\n(.*?)\r?\n```", re.IGNORECASE | re.DOTALL)


def _is_label_list(value) -> bool:
    return (
        isinstance(value, list)
        and all(isinstance(label, str) and label in _ALLOWED_LABELS for label in value)
        and len(value) == len(set(value))
    )


def parse_labels(response: str) -> set[str] | None:
    """Read an entire JSON label array, with at most one enclosing code fence."""
    text = response.strip()
    fence = _JSON_FENCE.fullmatch(text)
    try:
        labels = json.loads(fence[1] if fence else text)
    except json.JSONDecodeError:
        return None
    return set(labels) if _is_label_list(labels) else None


def _validate_case(row: dict, split: str, location: str) -> None:
    if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip():
        raise ValueError(f"{location} needs a nonempty case ID")
    prefix, separator, _ = row["id"].partition(":")
    id_split = prefix if separator and prefix in {"train", "dev", "test"} else split
    if id_split != split or row.get("split", split) != split:
        raise ValueError(f"{location} has a case ID or split outside {split!r}")
    messages = row.get("messages")
    if (
        not isinstance(messages, list)
        or len(messages) != 1
        or not isinstance(messages[0], dict)
        or messages[0].get("role") != "user"
        or not isinstance(messages[0].get("content"), str)
        or not messages[0]["content"].strip()
    ):
        raise ValueError(f"{location} needs exactly one nonempty user message")
    labels = row.get("labels")
    if not _is_label_list(labels) or not labels:
        raise ValueError(f"{location} needs a nonempty list of distinct canonical label names")


def load_cases(path: Path, split: str) -> tuple[list[dict], str, str]:
    """Read a JSONL split and hash its bytes and canonical scoring references."""
    contents = path.read_bytes()
    rows = []
    seen = set()
    reference = hashlib.sha256()
    for line_number, line in enumerate(contents.splitlines(), start=1):
        location = f"{path}:{line_number}"
        try:
            row = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{location} is not a JSON record") from exc
        _validate_case(row, split, location)
        case_id = row["id"]
        if case_id in seen:
            raise ValueError(f"{location} has duplicate case ID {case_id!r}")
        seen.add(case_id)
        serialized = json.dumps([case_id, sorted(row["labels"])], ensure_ascii=False, separators=(",", ":"))
        reference.update(serialized.encode("utf-8") + b"\n")
        rows.append(row)
    if not rows:
        raise ValueError(f"{path} contains no evaluation cases")
    return rows, hashlib.sha256(contents).hexdigest(), reference.hexdigest()


def _f1(tp: int, fp: int, fn: int) -> float:
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else 0.0


def _score(expected: Sequence[set[str]], predictions: Sequence[set[str] | None]) -> dict:
    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()
    valid = exact = 0
    for gold, parsed in zip(expected, predictions, strict=True):
        valid += parsed is not None
        exact += gold == parsed
        labels = parsed if parsed is not None else set()
        tp.update(gold & labels)
        fp.update(labels - gold)
        fn.update(gold - labels)
    per_label = {
        label: {"tp": tp[label], "fp": fp[label], "fn": fn[label], "f1": _f1(tp[label], fp[label], fn[label])}
        for label in LABELS
    }
    total = len(expected)
    return {
        "total": total,
        "macro_f1": sum(score["f1"] for score in per_label.values()) / len(LABELS),
        "micro_f1": _f1(sum(tp.values()), sum(fp.values()), sum(fn.values())),
        "exact_sets": exact,
        "exact_set_accuracy": exact / total,
        "valid_json": valid,
        "json_validity": valid / total,
        "per_label": per_label,
    }


def score_predictions(rows: Sequence[dict], responses: Sequence[str]) -> tuple[dict, dict, list[dict]]:
    """Return model scores, neutral-only scores, and the predictions used for scoring."""
    if not rows:
        raise ValueError("Scoring requires at least one case")
    expected = [set(row["labels"]) for row in rows]
    parsed = [parse_labels(response) for response in responses]
    predictions = [
        {
            "id": row["id"],
            "response": response,
            "labels": [label for label in LABELS if parsed_labels is not None and label in parsed_labels],
            "json_valid": parsed_labels is not None,
        }
        for row, response, parsed_labels in zip(rows, responses, parsed, strict=True)
    ]
    neutral = [{"neutral"}] * len(rows)
    return _score(expected, parsed), _score(expected, neutral), predictions
