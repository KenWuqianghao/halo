"""A local path classified as a data file loads, the form the rejection-sampling scripts emit; a
``load_from_disk``-only route reads just ``save_to_disk`` directories."""

import json
import os

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, Features, Value

from halo.data.sources import loading
from halo.data.sources.loading import load_dataset_from_source
from halo.data.sources.paths import parse_dataset_source

ROWS = [{"prompt": "a", "label": 0}, {"prompt": "b", "label": 1}, {"prompt": "c", "label": 2}]


def test_jsonl_file_loads_the_rows_it_contains(tmp_path):
    path = tmp_path / "samples.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in ROWS))

    assert parse_dataset_source(str(path))[0] == "local"
    loaded = load_dataset_from_source(str(path))

    train = loaded["train"] if not isinstance(loaded, Dataset) else loaded
    assert len(train) == len(ROWS), f"expected {len(ROWS)} rows, got {len(train)}"
    assert train["prompt"] == ["a", "b", "c"]


@pytest.mark.parametrize("suffix", [".json", ".parquet", ".csv"])
def test_every_advertised_file_extension_loads(tmp_path, suffix):
    """Each extension `parse_dataset_source` accepts needs a builder, or the claim is false."""
    path = tmp_path / f"samples{suffix}"
    dataset = Dataset.from_list(ROWS)
    if suffix == ".json":
        path.write_text(json.dumps(ROWS))
    elif suffix == ".parquet":
        dataset.to_parquet(str(path))
    else:
        dataset.to_csv(str(path))

    loaded = load_dataset_from_source(str(path))
    train = loaded["train"] if not isinstance(loaded, Dataset) else loaded
    assert len(train) == len(ROWS)


def test_saved_directory_still_loads_through_load_from_disk(tmp_path):
    """The file branch must not capture the directory form it shares a source type with."""
    directory = tmp_path / "saved"
    Dataset.from_list(ROWS).save_to_disk(str(directory))

    loaded = load_dataset_from_source(str(directory))
    assert len(loaded) == len(ROWS)


def test_a_missing_data_file_raises_a_named_error(tmp_path):
    """Fail loud and say which forms are legal: a silent empty dataset trains on nothing."""
    with pytest.raises(FileNotFoundError, match="save_to_disk"):
        load_dataset_from_source(str(tmp_path / "absent.jsonl"))


def test_local_parquet_preserves_schema_handles_empty_invalidates_and_fails_loud(tmp_path, monkeypatch):
    """Parquet-via-IPC keeps schema and cache backing, handles zero rows, invalidates edits, and fails loud."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_cache"))
    path = tmp_path / "typed.parquet"
    pq.write_table(
        pa.table(
            {
                "text": pa.array(["hello", None], type=pa.string()),
                "ids": pa.array([[1, 2], []], type=pa.list_(pa.int64())),
                "score": pa.array([1.5, None], type=pa.float32()),
            }
        ),
        path,
    )
    loaded = load_dataset_from_source(str(path))["train"]
    assert loaded.cache_files, "expected memory-mapped Arrow cache file for downstream map workers"
    assert loaded["text"] == ["hello", None]
    assert loaded["ids"] == [[1, 2], []]
    assert loaded["score"][0] == pytest.approx(1.5) and loaded["score"][1] is None

    # Cache hit on unchanged file, then invalidation when edited in-place.
    assert load_dataset_from_source(str(path))["train"]["text"] == ["hello", None]
    Dataset.from_dict({"text": ["updated", "rows", "third"]}).to_parquet(str(path))
    reloaded = load_dataset_from_source(str(path))["train"]
    assert reloaded["text"] == ["updated", "rows", "third"]

    empty_path = tmp_path / "empty.parquet"
    Dataset.from_dict({"text": []}, features=Features({"text": Value("string")})).to_parquet(str(empty_path))
    assert len(load_dataset_from_source(str(empty_path))["train"]) == 0

    bad_path = tmp_path / "corrupt.parquet"
    bad_path.write_bytes(b"not a parquet file")
    with pytest.raises((pa.ArrowInvalid, ValueError, FileNotFoundError)):
        load_dataset_from_source(str(bad_path))


def test_local_parquet_keeps_row_order_across_row_groups_and_batches(tmp_path, monkeypatch):
    """Row groups decode on parallel threads in one-row batches; the IPC stream still holds every row in file order."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_cache"))
    monkeypatch.setattr(loading, "_PARQUET_BATCH_BYTES", 1)
    monkeypatch.setattr(loading, "_PARQUET_BATCHES_AHEAD", 1)
    path = tmp_path / "groups.parquet"
    texts = [f"row {index}" for index in range(50)]
    pq.write_table(pa.table({"text": texts, "index": list(range(50))}), path, row_group_size=7)
    assert pq.ParquetFile(path).metadata.num_row_groups == 8

    loaded = load_dataset_from_source(str(path))["train"]
    assert loaded["text"] == texts
    assert loaded["index"] == list(range(50))


def test_local_parquet_decode_error_raises_and_leaves_no_partial_stream(tmp_path, monkeypatch):
    """A row group that fails to decode raises from the load while the other decode threads wait on full queues, and
    no IPC stream, finished or partial, is left in the cache."""
    cache = tmp_path / "hf_cache"
    monkeypatch.setenv("HF_DATASETS_CACHE", str(cache))
    monkeypatch.setattr(loading, "_PARQUET_BATCH_BYTES", 1)
    monkeypatch.setattr(loading, "_PARQUET_BATCHES_AHEAD", 1)
    path = tmp_path / "groups.parquet"
    pq.write_table(pa.table({"text": [f"row {index}" for index in range(40)]}), path, row_group_size=10)
    iter_batches = pq.ParquetFile.iter_batches

    def fail_on_row_group_1(self, *args, row_groups=None, **kwargs):
        if row_groups == [1]:
            raise OSError("row group 1 is unreadable")
        return iter_batches(self, *args, row_groups=row_groups, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", fail_on_row_group_1)
    with pytest.raises(FileNotFoundError, match="row group 1 is unreadable"):
        load_dataset_from_source(str(path))
    assert not [name for name in os.listdir(cache / "parquet-ipc") if not name.endswith(".lock")]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
