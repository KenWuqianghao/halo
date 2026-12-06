from datetime import date, datetime

from competition.calendar_recurrence.cases import build_cases
from competition.calendar_recurrence.score import score_rule


def test_monthly_skip_and_equivalent_serializations():
    start = date(2024, 1, 31)
    expected = [date(2024, month, 31) for month in (1, 3, 5, 7)]

    assert score_rule("RRULE:FREQ=MONTHLY;BYMONTHDAY=31;COUNT=4", start, expected)
    assert score_rule("COUNT=4;BYMONTHDAY=31;FREQ=MONTHLY", start, expected)
    assert not score_rule("FREQ=MONTHLY;BYMONTHDAY=31;COUNT=5", start, expected)


def test_inclusive_until_and_count_include_start():
    start = date(2024, 1, 2)
    expected = [date(2024, 1, day) for day in (2, 9, 16)]

    assert score_rule("FREQ=WEEKLY;BYDAY=TU;UNTIL=20240116", start, expected)
    assert score_rule("FREQ=WEEKLY;BYDAY=TU;COUNT=3", start, expected)
    assert not score_rule("FREQ=WEEKLY;BYDAY=TU;UNTIL=20240115", start, expected)


def test_explicit_week_start_is_used():
    start = date(2024, 1, 7)
    expected = [date(2024, 1, day) for day in (7, 9, 21, 23)]
    rule = "FREQ=WEEKLY;WKST=SU;INTERVAL=2;BYDAY=SU,TU;COUNT=4"

    assert score_rule(rule, start, expected)
    assert not score_rule(rule.replace("WKST=SU;", ""), start, expected)


def test_invalid_rules_fail():
    start = date(2024, 1, 2)
    expected = [start]
    for rule in (
        "FREQ=WEEKLY",
        "FREQ=WEEKLY;COUNT=1;COUNT=1",
        "FREQ=WEEKLY;COUNT=1;UNTIL=20240131",
        "FREQ=WEEKLY;BYDAY=WE;COUNT=1",
        "FREQ=WEEKLY;BYHOUR=9;COUNT=1",
        "FREQ=WEEKLY;INTERVAL=0;COUNT=1",
        "FREQ=WEEKLY;COUNT=+1",
        "FREQ=WEEKLY;BYMONTHDAY=2;COUNT=1",
        "FREQ=MONTHLY;BYMONTHDAY=0;COUNT=1",
        "FREQ=YEARLY;BYSETPOS=1;COUNT=1",
        "FREQ=WEEKLY;COUNT=99999",
        "FREQ=WEEKLY;UNTIL=20240102T000000Z",
        "RRULE:FREQ=WEEKLY;COUNT=1\nRDATE:20240104",
    ):
        assert not score_rule(rule, start, expected), rule


def test_generated_rules_match_independent_dates():
    for split in ("train", "dev", "test"):
        for case in build_cases(split, 20):
            assert score_rule(case.rule, case.start, case.dates), case


def test_splits_are_deterministic_and_keep_prompts_and_schedules_separate():
    train = build_cases("train", 20)
    dev = build_cases("dev", 20)
    test = build_cases("test", 20)

    assert train == build_cases("train", 20)
    assert {case.family for case in train} == {case.family for case in dev} == {case.family for case in test}
    assert len({case.prompt for case in [*train, *dev, *test]}) == 60
    assert max(case.start for case in train) < min(case.start for case in dev)
    assert max(case.start for case in dev) < min(case.start for case in test)


def test_arrow_timestamps_score_like_json_dates():
    rule = "FREQ=WEEKLY;BYDAY=TU;COUNT=2"
    assert score_rule(rule, "2024-01-02", ["2024-01-02", "2024-01-09"])
    assert score_rule(rule, datetime(2024, 1, 2), [datetime(2024, 1, 2), datetime(2024, 1, 9)])
