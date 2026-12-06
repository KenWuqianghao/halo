"""Score date-only recurrence rules by their complete occurrence lists."""

import re
from datetime import date, datetime, time
from itertools import islice

from dateutil.rrule import rrulestr

_KEYS = frozenset({"FREQ", "INTERVAL", "COUNT", "UNTIL", "BYDAY", "BYMONTHDAY", "BYMONTH", "BYSETPOS", "WKST"})
_FREQUENCIES = frozenset({"DAILY", "WEEKLY", "MONTHLY", "YEARLY"})
_WEEKDAY = r"(?:MO|TU|WE|TH|FR|SA|SU)"
_SELECTORS = {"BYMONTHDAY": (-31, 31), "BYMONTH": (1, 12), "BYSETPOS": (-366, 366)}


def _valid_selectors(fields: dict[str, str]) -> bool:
    frequency = fields["FREQ"]
    if "BYMONTHDAY" in fields and frequency == "WEEKLY":
        return False
    if "BYSETPOS" in fields and not {"BYMONTH", "BYMONTHDAY", "BYDAY"}.intersection(fields):
        return False
    if re.fullmatch(_WEEKDAY, fields.get("WKST", "MO")) is None:
        return False
    for key, (lower, upper) in _SELECTORS.items():
        if key in fields and any(
            re.fullmatch(r"[+-]?[0-9]+", value) is None or not lower <= int(value) <= upper or int(value) == 0
            for value in fields[key].split(",")
        ):
            return False
    if "BYDAY" not in fields:
        return True
    ordinal = r"[+-]?(?:[1-9]|[1-4][0-9]|5[0-3])" if frequency in {"MONTHLY", "YEARLY"} else ""
    weekday = rf"(?:{ordinal})?{_WEEKDAY}" if ordinal else _WEEKDAY
    return all(re.fullmatch(weekday, day) for day in fields["BYDAY"].split(","))


def score_rule(response: str, start: date, expected: list[date]) -> bool:
    """Compare a finite, all-day RRULE with the gold dates for one request."""
    parts = response.strip().removeprefix("RRULE:").split(";")
    fields = {}
    for part in parts:
        key, separator, value = part.partition("=")
        if not separator or key not in _KEYS or key in fields or not re.fullmatch(r"[A-Z0-9,+-]+", value):
            return False
        fields[key] = value

    if fields.get("FREQ") not in _FREQUENCIES or ("COUNT" in fields) == ("UNTIL" in fields):
        return False

    try:
        for key, maximum in (("INTERVAL", 24), ("COUNT", 50)):
            value = fields.get(key, "1")
            if re.fullmatch(r"[0-9]+", value) is None or not 1 <= int(value) <= maximum:
                return False
        if not _valid_selectors(fields):
            return False
        if "UNTIL" in fields:
            value = fields["UNTIL"]
            if not re.fullmatch(r"[0-9]{8}", value):
                return False
            until = datetime.strptime(value, "%Y%m%d").date()
            if not 0 <= (until - start).days <= 25 * 366:
                return False
        if "WKST" not in fields:
            fields["WKST"] = "MO"
        rule = rrulestr(
            ";".join(f"{key}={value}" for key, value in fields.items()), dtstart=datetime.combine(start, time())
        )
        actual = [occurrence.date() for occurrence in islice(rule, len(expected) + 1)]
    except (IndexError, OverflowError, TypeError, ValueError):
        return False
    return bool(actual) and actual[0] == start and actual == expected
