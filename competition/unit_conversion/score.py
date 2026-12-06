"""Compare machine-readable unit conversions with frozen reference answers."""

import json
from decimal import Decimal, InvalidOperation


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def score_answer(response: str, expected: dict[str, str | None]) -> bool:
    """Accept an exact rounded numeric value and unit, or the expected error."""
    try:
        parsed = json.loads(
            response, parse_float=Decimal, parse_int=Decimal, parse_constant=Decimal, object_pairs_hook=_unique_object
        )
    except (ValueError, InvalidOperation):
        return False
    expected = {key: value for key, value in expected.items() if value is not None}
    if not isinstance(parsed, dict) or parsed.keys() != expected.keys():
        return False
    if "error" in expected:
        return parsed == expected
    amount = parsed["value"]
    return (
        isinstance(amount, Decimal)
        and amount.is_finite()
        and amount == Decimal(expected["value"])
        and parsed["unit"] == expected["unit"]
    )
