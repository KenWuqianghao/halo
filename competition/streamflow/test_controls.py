"""Check the held-out threshold pair contract and its chart invariance."""

import json
from collections import defaultdict
from datetime import timedelta

import datasets
import pytest
from PIL import ImageChops

from competition.streamflow.controls import build_controls
from competition.streamflow.dataset import SPLITS


def _primary_windows(*, split_name: str = "test") -> datasets.Dataset:
    split = SPLITS["test"]
    site = split.sites[0]
    values = [100, 150, 200, 250, 300, 450, 500, 600, 550, 640, 700, 720]
    rows = []
    for index in range(2):
        start = split.start + timedelta(days=index * len(values))
        series = {(start + timedelta(days=offset)).isoformat(): value for offset, value in enumerate(values)}
        rows.append(
            {
                "id": f"origin-{index}",
                "split": split_name,
                "site_id": f"USGS-{site.id}",
                "window_start": start.isoformat(),
                "window_end": max(series),
                "source_values_json": json.dumps(series),
                "hidden_dates": [(start + timedelta(days=6)).isoformat()],
            }
        )
    return datasets.Dataset.from_list(rows)


def test_pair_has_identical_prompt_evidence_and_axes_with_opposite_answers(tmp_path):
    primary = _primary_windows()
    data = build_controls(primary, pairs=2)
    path = tmp_path / "test_threshold_pairs.parquet"
    data.to_parquet(path)
    reloaded = datasets.Dataset.from_parquet(str(path))
    reversed_source = build_controls(primary.select([1, 0]), pairs=2)

    assert list(reloaded["id"]) == list(reversed_source["id"])
    assert list(reloaded["image_sha256"]) == list(reversed_source["image_sha256"])
    assert reloaded.features["image"] == datasets.Image()
    pairs = defaultdict(list)
    for row in reloaded:
        assert row["split"] == "test"
        pairs[row["pair_id"]].append(row)

    assert len(reloaded) == 4
    assert len(pairs) == 2
    for members in pairs.values():
        below, above = sorted(members, key=lambda row: row["threshold_cfs"])
        assert below["id"] != above["id"]
        assert below["origin_id"] == above["origin_id"]
        assert below["messages"][0] == above["messages"][0]
        day = below["query_date"]
        assert day == above["query_date"]
        assert below["hidden_dates"] == above["hidden_dates"]
        assert day not in below["hidden_dates"]
        visible = json.loads(below["source_values_json"])
        assert (
            min(visible.values())
            < below["threshold_cfs"]
            < visible[day]
            < above["threshold_cfs"]
            < max(visible.values())
        )
        assert json.loads(below["target_json"]) == {
            "status": "answered",
            "answer": {"above": True},
            "evidence_dates": [day],
        }
        assert json.loads(above["target_json"]) == {
            "status": "answered",
            "answer": {"above": False},
            "evidence_dates": [day],
        }
        changes = ImageChops.difference(below["image"], above["image"])
        assert changes.getbbox() is not None
        assert changes.crop((0, 112, 96, 394)).getbbox() is None
        assert changes.crop((0, 394, changes.width, changes.height)).getbbox() is None


def test_control_rejects_windows_from_outside_the_primary_test_split():
    with pytest.raises(ValueError, match="primary test split"):
        build_controls(_primary_windows(split_name="dev"), pairs=1)
