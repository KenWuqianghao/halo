"""Generate disjoint calendar-recurrence examples and gold dates."""

import argparse
import calendar
import json
import random
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import combinations, product
from pathlib import Path

_WEEKDAYS = ("MO", "TU", "WE", "TH", "FR", "SA", "SU")
_SPLITS = {
    "train": (0, range(2000, 2013, 4), "Start on {start}. Schedule an event {description}."),
    "dev": (1, range(2016, 2021, 4), "The first date is {start}. I need an event that repeats {description}."),
    "test": (2, range(2024, 2033, 4), "From the first occurrence on {start}, keep this calendar event {description}."),
}
_FORMAT = " Return only one RFC 5545 RRULE for this all-day event, using Monday as the start of the week."


@dataclass
class Case:
    family: str
    prompt: str
    start: date
    dates: list[date]
    rule: str


def _weekday_names(days: tuple[int, ...]) -> str:
    return " and ".join(calendar.day_name[day] for day in days)


def _weekly(monday: date, days: tuple[int, int], interval: int, count: int) -> tuple[date, list[date], str, str]:
    dates = [monday + timedelta(days=7 * week * interval + day) for week in range((count + 1) // 2) for day in days][
        :count
    ]
    day_names = _weekday_names(days)
    day_codes = ",".join(_WEEKDAYS[day] for day in days)
    description = f"on {day_names} in every {interval}-week cycle, for {count} occurrences total"
    return dates[0], dates, f"FREQ=WEEKLY;INTERVAL={interval};BYDAY={day_codes};COUNT={count}", description


def _monthly(year: int, month: int, day: int, interval: int, count: int) -> tuple[date, list[date], str, str]:
    dates = []
    for offset in range(0, 12 * 20, interval):
        current_year, current_month = divmod(year * 12 + month - 1 + offset, 12)
        current_month += 1
        if calendar.monthrange(current_year, current_month)[1] >= day:
            dates.append(date(current_year, current_month, day))
        if len(dates) == count:
            break
    description = (
        f"on day {day} in every {interval}-month cycle, skipping months without that day, "
        f"until {count} events have occurred"
    )
    return dates[0], dates, f"FREQ=MONTHLY;INTERVAL={interval};BYMONTHDAY={day};COUNT={count}", description


def _ordinal(year: int, month: int, weekday: int, ordinal: int, months: int) -> tuple[date, list[date], str, str]:
    dates = []
    for offset in range(months):
        current_year, current_month = divmod(year * 12 + month - 1 + offset, 12)
        current_month += 1
        days = [
            day
            for day in range(1, calendar.monthrange(current_year, current_month)[1] + 1)
            if date(current_year, current_month, day).weekday() == weekday
        ]
        dates.append(date(current_year, current_month, days[ordinal - 1 if ordinal > 0 else ordinal]))
    until = dates[-1]
    name = {1: "first", 2: "second", -1: "last", -2: "second-to-last"}[ordinal]
    description = f"on the {name} {calendar.day_name[weekday]} of each month through {until.isoformat()}, inclusive"
    return dates[0], dates, f"FREQ=MONTHLY;BYDAY={ordinal}{_WEEKDAYS[weekday]};UNTIL={until:%Y%m%d}", description


def _leap(year: int, count: int) -> tuple[date, list[date], str, str]:
    dates = [date(y, 2, 29) for y in range(year, year + 4 * count + 5) if calendar.isleap(y)][:count]
    description = f"on February 29 in leap years only, for {count} occurrences including the first"
    return dates[0], dates, f"FREQ=YEARLY;BYMONTH=2;BYMONTHDAY=29;COUNT={count}", description


def build_cases(split: str, count: int) -> list[Case]:
    """Build a deterministic, stratified prefix with disjoint anchor dates and selectors across splits."""
    partition, years, template = _SPLITS[split]
    rng = random.Random(partition)
    weekly = [
        _weekly(date(year, 1, 1) + timedelta(days=(-date(year, 1, 1).weekday()) % 7 + week * 7), days, interval, total)
        for days, interval in list(product(combinations(range(7), 2), (1, 2, 3)))[partition :: len(_SPLITS)]
        for year, week, total in product(years, (1, 9, 19, 29), range(3, 10))
    ]
    days_and_intervals = list(product((28, 29, 30, 31), range(1, 6)))[partition :: len(_SPLITS)]
    monthly = [
        _monthly(year, month, day, interval, total)
        for day, interval in days_and_intervals
        for year, month, total in product(years, (1, 3, 5, 7), range(3, 10))
    ]
    ordinal = [
        _ordinal(year, month, weekday, rank, total)
        for weekday, rank in list(product(range(7), (1, 2, -1, -2)))[partition :: len(_SPLITS)]
        for year, month, total in product(years, (2, 4, 6, 8), range(3, 10))
    ]
    pools = {"weekly": weekly, "month_day": monthly, "month_ordinal": ordinal}
    for pool in pools.values():
        rng.shuffle(pool)
    leap = [_leap(year, total) for year, total in product(years, (2, 3, 4, 5))]
    rng.shuffle(leap)
    pools["yearly"] = leap

    if not 4 <= count <= sum(map(len, pools.values())):
        raise ValueError("Case count must cover every family and fit the split.")
    cases = []
    while len(cases) < count:
        for family, pool in pools.items():
            if pool and len(cases) < count:
                start, dates, rule, description = pool.pop()
                prompt = template.format(start=start.isoformat(), description=description) + _FORMAT
                cases.append(Case(family, prompt, start, dates, rule))
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=_SPLITS, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cases = build_cases(args.split, args.count)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        for case in cases:
            messages = [{"role": "user", "content": case.prompt}]
            row = {"prompt": messages}
            if args.split == "train":
                messages.append({"role": "assistant", "content": "RRULE:" + case.rule})
            else:
                row.update(
                    family=case.family, start=case.start.isoformat(), dates=[day.isoformat() for day in case.dates]
                )
            output.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
