#!/usr/bin/env python
"""``coordinated_dataset_transform`` stages its intermediate maps beside the published copy. With HF's map cache
off, ``datasets`` writes each into one process-lifetime ``$TMPDIR/hf_datasets-*`` directory, on the root
filesystem when only ``HF_DATASETS_CACHE`` moved."""

import os

import datasets
import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset, DatasetDict, load_from_disk
from datasets import fingerprint as hf_fingerprint

import halo.data.pipeline.coordinated_map as coordinated_map_mod
from halo.data.pipeline.coordinated_map import (
    coordinated_balanced_arrow_map,
    coordinated_dataset_transform,
    coordinated_filter,
    coordinated_map,
    coordinated_pack,
    scratch_dataset_maps,
)
from halo.data.pipeline.map_cache_key import CACHE_KEY_ATTR

ROWS = 8
MAPS = 3


def _add_one(row):
    return {"x": row["x"] + 1}


def _is_even(row):
    return row["x"] % 2 == 0


def _double_arrow(batch: pa.Table) -> pa.Table:
    return pa.table({"input_ids": [[val, val] for val in batch.column("x").to_pylist()]})


class _BoundMethodOwner:
    def map_row(self, row):
        return {"x": row["x"] + 1}


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    """``(source, tmpdir, cache)``: an on-disk source, an empty TMPDIR, and the datasets cache."""
    tmpdir, cache = tmp_path / "tmpdir", tmp_path / "hf_datasets"
    tmpdir.mkdir()
    monkeypatch.setenv("TMPDIR", str(tmpdir))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(cache))
    # No directory opened yet: an unredirected uncached map would open its own under this TMPDIR.
    monkeypatch.setattr(hf_fingerprint, "_TEMP_DIR_FOR_TEMP_CACHE_FILES", None)
    Dataset.from_dict({"x": list(range(ROWS))}).save_to_disk(str(tmp_path / "source"))
    return load_from_disk(str(tmp_path / "source")), tmpdir, cache


def _mapping_transform(source: Dataset, written: list[str], *, fail: bool = False):
    """``MAPS`` chained maps over ``source``, recording the file each one wrote."""

    def transform() -> Dataset:
        rows = source
        for _ in range(MAPS):
            rows = rows.map(lambda row: {"x": row["x"] + 1})
            written.extend(entry["filename"] for entry in rows.cache_files)
        if fail:
            raise ValueError("preparation failed")
        return rows

    return transform


def _unlocked_entries(cache) -> list[str]:
    """What the datasets cache holds besides the publish lock (which filelock may remove on release)."""
    return sorted(name for name in os.listdir(cache) if not name.endswith(".lock"))


def _assert_staged_and_removed(written: list[str], tmpdir, cache) -> None:
    assert len(written) == MAPS, f"every map over an on-disk input writes a file: {written}"
    staging = {os.path.dirname(path) for path in written}
    assert len(staging) == 1, f"the maps of one transform share one staging directory: {staging}"
    (staging_dir,) = staging
    assert os.path.dirname(staging_dir) == str(cache), f"staged outside HF_DATASETS_CACHE: {staging_dir}"
    assert os.path.basename(staging_dir).startswith("transform-"), staging_dir
    assert not os.path.exists(staging_dir), f"the staging directory outlived the transform: {staging_dir}"
    assert list(tmpdir.iterdir()) == [], f"the maps wrote under TMPDIR: {list(tmpdir.iterdir())}"
    assert datasets.is_caching_enabled(), "the map cache stays off past the transform"
    assert hf_fingerprint._TEMP_DIR_FOR_TEMP_CACHE_FILES is None, "datasets' own temp directory was not restored"


def test_a_transform_stages_its_maps_in_the_datasets_cache_and_keeps_only_the_published_copy(dirs):
    source, tmpdir, cache = dirs
    written: list[str] = []

    prepared = coordinated_dataset_transform(source, _mapping_transform(source, written), "staging", {})

    assert prepared["x"] == [x + MAPS for x in range(ROWS)]
    _assert_staged_and_removed(written, tmpdir, cache)
    assert _unlocked_entries(cache) == [getattr(prepared, CACHE_KEY_ATTR)], os.listdir(cache)


def test_a_failing_transform_leaves_no_staged_maps_behind(dirs):
    source, tmpdir, cache = dirs
    written: list[str] = []

    with pytest.raises(ValueError, match="preparation failed"):
        coordinated_dataset_transform(source, _mapping_transform(source, written, fail=True), "staging", {})

    _assert_staged_and_removed(written, tmpdir, cache)
    assert _unlocked_entries(cache) == [], os.listdir(cache)


def test_scratch_dataset_maps_skips_cache_fingerprinting_and_stamps_unique_files(tmp_path, monkeypatch):
    """Inside ``scratch_dataset_maps``, coordinated ops bypass expensive callable/tokenizer fingerprinting while still
    writing under the staging directory and stamping distinct downstream keys."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))

    def fail_if_called(*args, **kwargs):
        raise AssertionError("map_cache_file_name must not run inside scratch_dataset_maps")

    monkeypatch.setattr(coordinated_map_mod, "map_cache_file_name", fail_if_called)

    staging = tmp_path / "staging"
    ds = Dataset.from_dict({"x": list(range(ROWS))})
    splits = DatasetDict({"train": ds, "test": ds.select(range(4))})
    weights = np.arange(1, ROWS + 1)

    with scratch_dataset_maps(str(staging)):
        mapped_single = coordinated_map(ds, _add_one, desc="add-1", num_proc=1)
        mapped_pooled = coordinated_map(ds, _add_one, desc="add-2", num_proc=2)
        assert mapped_single["x"] == [x + 1 for x in range(ROWS)]
        assert mapped_pooled["x"] == [x + 1 for x in range(ROWS)]

        stamp_single = getattr(mapped_single, CACHE_KEY_ATTR)
        stamp_pooled = getattr(mapped_pooled, CACHE_KEY_ATTR)
        assert stamp_single.startswith("scratch-map-") and stamp_single.endswith(".arrow")
        assert stamp_pooled.startswith("scratch-map-") and stamp_pooled.endswith(".arrow")
        assert stamp_single != stamp_pooled
        assert all(os.path.dirname(entry["filename"]) == str(staging) for entry in mapped_single.cache_files)

        mapped_splits = coordinated_map(splits, _add_one, desc="splits", num_proc=1)
        for split in ("train", "test"):
            split_stamp = getattr(mapped_splits[split], CACHE_KEY_ATTR)
            assert split_stamp.startswith("scratch-map-") and split_stamp.endswith(f"_{split}.arrow")
            assert mapped_splits[split]["x"] == [x + 1 for x in range(len(splits[split]))]

        filtered = coordinated_filter(ds, _is_even, desc="even", num_proc=1)
        filter_stamp = getattr(filtered, CACHE_KEY_ATTR)
        assert filter_stamp.startswith("scratch-filter-") and filter_stamp.endswith(".arrow")
        assert filtered["x"] == [0, 2, 4, 6]

        bal_single = coordinated_balanced_arrow_map(ds, _double_arrow, weights, desc="bal-1", num_proc=1)
        bal_pooled = coordinated_balanced_arrow_map(ds, _double_arrow, weights, desc="bal-2", num_proc=2)
        expected_ids = [[x, x] for x in range(ROWS)]
        assert bal_single["input_ids"] == expected_ids
        assert bal_pooled["input_ids"] == expected_ids

        bal_stamp_1 = getattr(bal_single, CACHE_KEY_ATTR)
        bal_stamp_2 = getattr(bal_pooled, CACHE_KEY_ATTR)
        assert bal_stamp_1.startswith("scratch-map-") and bal_stamp_1.endswith(".arrow")
        assert bal_stamp_2.startswith("scratch-map-") and bal_stamp_2.endswith(".arrow")
        assert bal_stamp_1 != bal_stamp_2

        packed = coordinated_pack(bal_pooled, seq_length=8, strategy="bfd", split="train", num_proc=1)
        assert sum(len(row) for row in packed["input_ids"]) == 2 * ROWS

    assert not staging.exists()


def test_coordinated_maps_outside_scratch_still_use_deterministic_cache_names(tmp_path, monkeypatch):
    """Outside ``scratch_dataset_maps``, coordinated ops still hash into deterministic ``cache-*.arrow`` files."""
    cache = tmp_path / "hf_datasets"
    monkeypatch.setenv("HF_DATASETS_CACHE", str(cache))

    calls: list[str] = []
    real_cache_name = coordinated_map_mod.map_cache_file_name

    def spy_cache_name(*args, **kwargs):
        name = real_cache_name(*args, **kwargs)
        calls.append(name)
        return name

    monkeypatch.setattr(coordinated_map_mod, "map_cache_file_name", spy_cache_name)

    ds = Dataset.from_dict({"x": list(range(ROWS))})
    weights = np.arange(1, ROWS + 1)

    first = coordinated_map(ds, _add_one, desc="det", num_proc=1)
    second = coordinated_map(ds, _add_one, desc="det", num_proc=1)
    balanced = coordinated_balanced_arrow_map(ds, _double_arrow, weights, desc="det-bal", num_proc=1)

    assert len(calls) == 3
    stamp_first = getattr(first, CACHE_KEY_ATTR)
    stamp_second = getattr(second, CACHE_KEY_ATTR)
    stamp_bal = getattr(balanced, CACHE_KEY_ATTR)
    assert stamp_first.startswith("cache-") and stamp_first.endswith(".arrow")
    assert stamp_first == stamp_second
    assert stamp_bal.startswith("cache-") and stamp_bal.endswith(".arrow")
    assert (cache / stamp_first).is_file()
    assert (cache / stamp_bal).is_file()


def test_scratch_dataset_maps_still_rejects_managed_kwargs_and_bound_methods(tmp_path, monkeypatch):
    """Fail-loud validation runs before skipping cache fingerprinting inside ``scratch_dataset_maps``."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))
    ds = Dataset.from_dict({"x": list(range(ROWS))})
    owner = _BoundMethodOwner()

    with scratch_dataset_maps(str(tmp_path / "staging")):
        with pytest.raises(TypeError, match="load_from_cache_file"):
            coordinated_map(ds, _add_one, desc="bad-kwarg", num_proc=1, load_from_cache_file=False)
        with pytest.raises(TypeError, match="bound method"):
            coordinated_map(ds, owner.map_row, desc="bound", num_proc=2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
