"""Regression tests for chart ground truth and publishable split artifacts."""

import hashlib
import json
from collections import Counter
from datetime import date, timedelta

import datasets

from competition.streamflow.dataset import SPLITS, answer_for_task, build_dataset, parse_daily_values

ABSTAIN = {"status": "abstain", "answer": None, "evidence_dates": []}


def test_threshold_question_requires_a_visible_marker():
    dates = [date(2019, 2, 3), date(2019, 2, 4), date(2019, 2, 5)]
    values = [100, None, 300]

    assert answer_for_task("above_threshold", dates, values, threshold=200, query_date=dates[1]) == ABSTAIN
    assert answer_for_task("above_threshold", dates, values, threshold=200, query_date=dates[0]) == {
        "status": "answered",
        "answer": {"above": False},
        "evidence_dates": ["2019-02-03"],
    }


def test_longest_interval_counts_calendar_days_and_stops_at_a_gap():
    dates = [date(2020, 2, 27) + timedelta(days=index) for index in range(8)]
    values = [80, 220, 350, 340, None, 200, 250, 80]

    assert answer_for_task("longest_interval", dates, values, threshold=150) == {
        "status": "answered",
        "answer": {"start_date": "2020-02-28", "end_date": "2020-03-01", "duration_days": 3},
        "evidence_dates": ["2020-02-28", "2020-03-01"],
    }
    assert answer_for_task("longest_interval", dates, values, threshold=80) == {
        "status": "answered",
        "answer": {"start_date": "2020-02-28", "end_date": "2020-03-01", "duration_days": 3},
        "evidence_dates": ["2020-02-28", "2020-03-01"],
    }
    assert answer_for_task("longest_interval", dates, [80, 220, 350, 80, None, 200, 250, 80], threshold=150) == ABSTAIN


def test_two_equal_highest_points_cannot_prove_a_unique_peak():
    dates = [date(2019, 2, 3), date(2019, 2, 4), date(2019, 2, 5)]

    assert answer_for_task("peak_date", dates, [300, 180, 300]) == ABSTAIN
    assert answer_for_task("peak_date", dates, [300, None, 180]) == {
        "status": "answered",
        "answer": {"peak_date": "2019-02-03"},
        "evidence_dates": ["2019-02-03"],
    }


def test_api_rows_keep_only_approved_daily_mean_discharge_for_the_site():
    properties = {
        "monitoring_location_id": "USGS-01463500",
        "parameter_code": "00060",
        "statistic_id": "00003",
        "approval_status": "Approved",
        "unit_of_measure": "ft^3/s",
        "time": "2003-01-01",
        "value": "230.5",
    }
    features = [
        {"properties": properties},
        {"properties": properties | {"time": "2003-01-02", "approval_status": "Provisional"}},
        {"properties": properties | {"time": "2003-01-03", "statistic_id": "00001"}},
        {"properties": properties | {"time": "2003-01-04", "monitoring_location_id": "USGS-01646500"}},
        {"properties": properties | {"time": "2003-01-05", "value": None}},
    ]

    assert parse_daily_values("01463500", features) == {date(2003, 1, 1): 230.5}


def test_splits_hold_out_sites_watersheds_dates_and_rendering():
    train, dev, test = (SPLITS[name] for name in ("train", "dev", "test"))

    assert train.end < dev.start <= dev.end < test.start
    assert len({split.style for split in (train, dev, test)}) == 3
    assert len({split.prompt_family for split in (train, dev, test)}) == 3
    all_sites = [site for split in (train, dev, test) for site in split.sites]
    assert len({site.id for site in all_sites}) == len(all_sites)
    assert len({site.watershed[:8] for site in all_sites}) == len(all_sites)


def test_parquet_preserves_one_image_and_matching_assistant_target_per_stable_id(tmp_path):
    split = SPLITS["train"]
    site = split.sites[0]
    window = (100, 118, 430, 430, 100, 250, 251, 860, 430, 100, 101, 120)
    observed = {
        split.start + timedelta(days=index): float(window[index % len(window)] + index // len(window))
        for index in range(450)
    }
    data = build_dataset(split, {site.id: observed}, limit=30)
    path = tmp_path / "charts.parquet"
    data.to_parquet(path)
    reloaded = datasets.Dataset.from_parquet(str(path))

    assert reloaded.features["image"] == datasets.Image()
    assert list(reloaded["id"]) == list(data["id"])
    limited = build_dataset(split, {site.id: observed}, limit=8)
    frozen = dict(
        zip(reloaded["id"], zip(reloaded["target_json"], reloaded["image_sha256"], strict=True), strict=True)
    )
    for row in limited.select_columns(["id", "target_json", "image_sha256"]):
        assert frozen[row["id"]] == (row["target_json"], row["image_sha256"])
    assert len(frozen) == len(set(reloaded["image_sha256"])) == len(reloaded) == 30
    raw_images = reloaded.cast_column("image", datasets.Image(decode=False))["image"]
    for row, raw_image in zip(reloaded, raw_images, strict=True):
        assert row["image"].mode == "RGB"
        assert hashlib.sha256(raw_image["bytes"]).hexdigest() == row["image_sha256"]
        assert [message["role"] for message in row["messages"]] == ["user", "assistant"]
        assert row["messages"][1]["content"] == row["target_json"]
        assert json.loads(row["target_json"])["status"] in {"answered", "abstain"}
    threshold_labels = []
    interval_labels = Counter()
    for row in reloaded.select_columns(["task", "hidden_dates", "query_date", "target_json"]):
        answer = json.loads(row["target_json"])
        if row["task"] == "above_threshold":
            threshold_labels.append(answer["answer"]["above"] if answer["answer"] is not None else None)
            if row["hidden_dates"]:
                assert row["hidden_dates"] == [row["query_date"]]
                assert answer == ABSTAIN
        elif row["task"] == "longest_interval":
            duration = answer["answer"]["duration_days"] if answer["answer"] is not None else 0
            interval_labels[duration] += 1
            if duration == 1:
                assert answer["evidence_dates"] == [answer["answer"]["start_date"]]

    assert Counter(threshold_labels) == {True: 4, False: 4, None: 2}
    assert threshold_labels != [True, False, True, False, None] * 2
    assert interval_labels == {0: 1, 1: 2, 4: 7}
