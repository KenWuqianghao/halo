"""Canonical receipt labels and exact extraction metrics for CORD v2."""

import json
import re
import unicodedata
from collections import Counter

FIELDS = ("name", "quantity", "line_total")
PROMPT = (
    "Read the receipt image. Return one JSON object with keys total and items. "
    "For each menu line, return name, quantity, and line_total in items. "
    "Copy the printed strings, including currency and separators. Use null for missing values. "
    "Keep repeated lines. Use the final printed total; leave it null when it is missing."
)


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def _source_value(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, list):
        return _normalize(" ".join(str(part) for part in value)) or None
    return _normalize(str(value)) or None


def receipt_target(annotation: str) -> dict:
    """Read the print annotations without inferring a price or consolidating items."""
    gt = json.loads(annotation)["gt_parse"]
    items = gt.get("menu") or []
    if isinstance(items, dict):
        items = [items]
    normalized = []
    for item in items:
        value = {
            "name": _source_value(item.get("nm")),
            "quantity": _source_value(item.get("cnt")),
            "line_total": _source_value(item.get("price")),
        }
        normalized.append(value)
    return {"total": _source_value((gt.get("total") or {}).get("total_price")), "items": normalized}


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("The receipt output has a repeated key.")
    return value


def _is_nullable_text(value: object) -> bool:
    return value is None or isinstance(value, str)


def parse_output(output: str) -> dict | None:
    """Accept a schema-conforming JSON object, optionally enclosed in one JSON fence."""
    output = output.strip()
    fenced = re.fullmatch(r"```(?:json)?\s+(.*?)\s*```", output, re.DOTALL | re.IGNORECASE)
    if fenced:
        output = fenced.group(1)
    try:
        value = json.loads(output, object_pairs_hook=_unique_object)
    except ValueError:
        return None
    if not isinstance(value, dict) or set(value) != {"total", "items"}:
        return None
    if not _is_nullable_text(value["total"]) or not isinstance(value["items"], list):
        return None
    for item in value["items"]:
        if not isinstance(item, dict) or set(item) != set(FIELDS):
            return None
        if not all(_is_nullable_text(item[field]) for field in FIELDS):
            return None
        for field in FIELDS:
            if item[field] is not None:
                item[field] = _normalize(item[field])
    if value["total"] is not None:
        value["total"] = _normalize(value["total"])
    return value


def _items(target: dict) -> Counter:
    return Counter(tuple(item[field] for field in FIELDS) for item in target["items"])


def compare(prediction: dict | None, target: dict) -> dict[str, int]:
    """Count multiset item matches and exact receipt totals."""
    reference = _items(target)
    given = Counter() if prediction is None else _items(prediction)
    known_total = target["total"] is not None
    same_total = prediction is not None and prediction["total"] == target["total"]
    return {
        "valid": int(prediction is not None),
        "exact": int(same_total and given == reference),
        "known_totals": int(known_total),
        "correct_total": int(known_total and same_total),
        "missing_totals": int(not known_total),
        "correct_missing_total": int(not known_total and same_total),
        "reference_items": reference.total(),
        "predicted_items": given.total(),
        "correct_items": (given & reference).total(),
    }
