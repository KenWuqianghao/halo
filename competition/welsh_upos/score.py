"""Score and validate Welsh Universal Dependencies tag sequences."""

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

from competition.welsh_upos.cases import UPOS_TAGS


def _valid_tags(values) -> bool:
    return isinstance(values, list) and all(isinstance(tag, str) and tag in UPOS_TAGS for tag in values)


def _validate_case(row: dict, split: str, location: str) -> None:
    if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip():
        raise ValueError(f"{location} needs a nonempty case ID")
    if row.get("split", split) != split:
        raise ValueError(f"{location} belongs to {row['split']!r}, expected {split!r}")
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
    if row.get("answer_format", "sequence") not in {"sequence", "corrections"}:
        raise ValueError(f"{location} has an unsupported answer format")
    tokens = row.get("tokens")
    if not isinstance(tokens, list) or not tokens or not all(isinstance(token, str) and token for token in tokens):
        raise ValueError(f"{location} needs a nonempty token list")
    for field in ("tags", "lookup"):
        values = row.get(field)
        if not _valid_tags(values) or len(values) != len(tokens):
            raise ValueError(f"{location} needs one valid UPOS tag per token in {field!r}")
    unseen = row.get("unseen")
    if (
        not isinstance(unseen, list)
        or len(unseen) != len(tokens)
        or not all(isinstance(flag, bool) for flag in unseen)
    ):
        raise ValueError(f"{location} needs one boolean unseen flag per token")


def load_cases(path: Path, split: str) -> tuple[list[dict], str, str]:
    """Read one frozen JSONL split and hash both its bytes and its scoring reference."""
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
        refs = [row[key] for key in ("id", "tokens", "tags", "lookup", "unseen")]
        reference.update(json.dumps(refs, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n")
        rows.append(row)
    if not rows:
        raise ValueError(f"{path} contains no evaluation cases")
    return rows, hashlib.sha256(contents).hexdigest(), reference.hexdigest()


def _score(rows: Sequence[dict], predictions: Sequence[list[str]]) -> dict:
    if not rows:
        raise ValueError("Scoring requires at least one case")
    token_correct = sentence_correct = aligned = 0
    length_aligned = valid_tag_count = known_correct = unseen_correct = known_total = unseen_total = 0
    for row, prediction in zip(rows, predictions, strict=True):
        expected = row["tags"]
        matches_length = len(prediction) == len(expected)
        valid = bool(prediction) and all(tag in UPOS_TAGS for tag in prediction)
        length_aligned += matches_length
        valid_tag_count += valid
        aligned += matches_length and valid
        unseen = row["unseen"]
        unseen_total += sum(unseen)
        known_total += len(expected) - sum(unseen)
        if matches_length and valid:
            matches = [predicted == gold for predicted, gold in zip(prediction, expected, strict=True)]
            sentence_correct += all(matches)
            token_correct += sum(matches)
            known_correct += sum(correct and not unknown for correct, unknown in zip(matches, unseen, strict=True))
            unseen_correct += sum(correct and unknown for correct, unknown in zip(matches, unseen, strict=True))

    token_total = known_total + unseen_total
    sentence_total = len(rows)
    return {
        "token_correct": token_correct,
        "token_total": token_total,
        "token_accuracy": token_correct / token_total,
        "sentence_correct": sentence_correct,
        "sentence_total": sentence_total,
        "sentence_accuracy": sentence_correct / sentence_total,
        "aligned_sentences": aligned,
        "length_aligned_sentences": length_aligned,
        "valid_tag_sentences": valid_tag_count,
        "alignment_rate": aligned / sentence_total,
        "known_token_correct": known_correct,
        "known_token_total": known_total,
        "known_token_accuracy": known_correct / known_total if known_total else None,
        "unseen_token_correct": unseen_correct,
        "unseen_token_total": unseen_total,
        "unseen_token_accuracy": unseen_correct / unseen_total if unseen_total else None,
    }


def parse_tags(case: dict, response: str) -> list[str]:
    """Decode a full sequence or apply well-formed sparse edits to the lookup."""
    entries = response.split()
    if case.get("answer_format") != "corrections":
        return entries
    prediction = list(case["lookup"])
    if entries == ["NONE"]:
        return prediction
    if not entries:
        return []
    indices = {str(index): index - 1 for index in range(1, len(prediction) + 1)}
    seen = set()
    for entry in entries:
        position, separator, tag = entry.partition("=")
        if not separator or position not in indices or position in seen or tag not in UPOS_TAGS:
            return []
        seen.add(position)
        prediction[indices[position]] = tag
    return prediction


def score_predictions(rows: Sequence[dict], responses: Sequence[str]) -> tuple[dict, dict]:
    """Return scores with strict output and lookup fallback, plus the lookup baseline."""
    prediction = [parse_tags(row, response) for row, response in zip(rows, responses, strict=True)]
    scores = _score(rows, prediction)
    fallback = [
        tags if len(tags) == len(row["tags"]) and all(tag in UPOS_TAGS for tag in tags) else row["lookup"]
        for row, tags in zip(rows, prediction, strict=True)
    ]
    scores["lookup_fallback"] = _score(rows, fallback)
    return scores, _score(rows, [row["lookup"] for row in rows])
