#!/usr/bin/env python
"""``coordinated_pack`` and its rank-stable cache id (:func:`halo.data.pipeline.coordinated_map.coordinated_pack`).
Its rows cannot depend on the worker count, since TRL packs each 1000-row batch alone; its file name stays stable
though HF's ``_fingerprint`` diverges across ranks after the upstream map+filter chain."""

from __future__ import annotations

import os
import tempfile
from typing import get_args

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset
from trl.data_utils import _pack_bfd, pack_dataset

from halo.data.pipeline.bfd_pack import pack_bfd
from halo.data.pipeline.coordinated_map import _TRL_PACKERS, coordinated_pack
from halo.data.pipeline.map_cache_key import _RENDER_LIBRARY_VERSIONS, rank_stable_dataset_id, stamp_cache_key
from halo.data.preprocessed.metadata import _PackingStrategy

# Not a multiple of the 1000-row batch, so any contiguous worker split lands inside a batch.
_DOCUMENTS = 2_503
_SEQ_LENGTH = 64


def _on_disk_dataset(dirpath: str, data: dict, fingerprint: str) -> Dataset:
    ds = Dataset.from_dict(data)
    ds.save_to_disk(dirpath)
    reloaded = Dataset.load_from_disk(dirpath)
    # Force another ``_fingerprint`` to mimic ranks that read the same shards and diverge after upstream operations.
    reloaded._fingerprint = fingerprint
    return reloaded


def test_same_cache_files_same_id_across_fingerprints() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        rank0 = _on_disk_dataset(tmp, {"x": list(range(16))}, fingerprint="rank0-fp")
        rank1 = _on_disk_dataset(tmp, {"x": list(range(16))}, fingerprint="rank1-fp")
        assert rank0._fingerprint != rank1._fingerprint, f"{rank0._fingerprint!r} vs {rank1._fingerprint!r}"
        assert rank_stable_dataset_id(rank0) == rank_stable_dataset_id(rank1), (
            f"{rank_stable_dataset_id(rank0)!r} vs {rank_stable_dataset_id(rank1)!r}"
        )


def test_different_cache_files_different_id() -> None:
    with tempfile.TemporaryDirectory() as tmp_a, tempfile.TemporaryDirectory() as tmp_b:
        ds_a = _on_disk_dataset(tmp_a, {"x": list(range(16))}, fingerprint="fp")
        ds_b = _on_disk_dataset(tmp_b, {"x": list(range(32))}, fingerprint="fp")
        assert rank_stable_dataset_id(ds_a) != rank_stable_dataset_id(ds_b), "different shards → different ids"


def test_in_memory_fallback() -> None:
    ds = Dataset.from_dict({"x": [1, 2, 3]})
    ds._fingerprint = "manual-fp"
    assert rank_stable_dataset_id(ds) == "manual-fp", "in-memory fallback uses _fingerprint"


def test_in_memory_fallback_default() -> None:
    """Missing ``_fingerprint`` falls back to the sentinel string."""

    class _Bare:
        cache_files = []

    assert rank_stable_dataset_id(_Bare()) == "nofp", "missing _fingerprint → 'nofp'"


def test_toolkit_stamp_wins_over_cache_files() -> None:
    """HF's ``cache_files`` differs between the rank that wrote a ``.map(num_proc=64)`` cache and those that loaded
    it, defeating inference. The stamp set inside :func:`coordinated_dataset_operation` is the source of truth."""
    with tempfile.TemporaryDirectory() as tmp_a, tempfile.TemporaryDirectory() as tmp_b:
        # Different shards and fingerprints with the same stamp: the stamp wins.
        rank_writer = _on_disk_dataset(tmp_a, {"x": list(range(16))}, fingerprint="writer-fp")
        rank_loader = _on_disk_dataset(tmp_b, {"x": list(range(16))}, fingerprint="loader-fp")
        stamp_cache_key(rank_writer, "cache-deadbeefcafebabe.arrow")
        stamp_cache_key(rank_loader, "cache-deadbeefcafebabe.arrow")
        writer_files = sorted(cf["filename"] for cf in rank_writer.cache_files)
        loader_files = sorted(cf["filename"] for cf in rank_loader.cache_files)
        assert writer_files != loader_files, "test setup: cache_files diverge between simulated writer/loader"
        assert rank_stable_dataset_id(rank_writer) == rank_stable_dataset_id(rank_loader), (
            "toolkit stamp overrides cache_files + _fingerprint"
        )
        assert rank_stable_dataset_id(rank_writer) == "cache-deadbeefcafebabe.arrow", (
            "stamp value is the cache_file_name itself"
        )


@pytest.fixture
def documents(tmp_path, monkeypatch) -> Dataset:
    """On-disk token rows of mixed lengths: empty documents, short ones and ones longer than a packed row."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    rng = np.random.default_rng(0)
    long_documents = rng.random(_DOCUMENTS) < 0.1
    lengths = np.where(
        long_documents, rng.integers(_SEQ_LENGTH, 3 * _SEQ_LENGTH, _DOCUMENTS), rng.integers(0, 40, _DOCUMENTS)
    )
    ids = [rng.integers(1, 1000, n).tolist() for n in lengths]
    Dataset.from_dict({"input_ids": ids, "attention_mask": [[1] * len(row) for row in ids]}).save_to_disk(
        str(tmp_path / "documents")
    )
    return Dataset.load_from_disk(str(tmp_path / "documents"))


def _rows(dataset: Dataset) -> list[dict]:
    return dataset.with_format(None)[:]


@pytest.mark.parametrize("strategy", get_args(_PackingStrategy))
def test_the_pack_is_trls_single_process_pack_at_any_worker_count(documents, tmp_path, monkeypatch, strategy):
    """Rows, features and format equal TRL's one-process pack at 1, 2 and 3 workers, less the attention_mask the
    collator would drop. TRL's own map at 3 workers packs other rows on this input, so a forwarded worker count
    would fail."""
    uncached = {"keep_in_memory": True}
    reference = pack_dataset(documents, _SEQ_LENGTH, strategy, map_kwargs=uncached).remove_columns("attention_mask")
    # The one column halo adds: wrapped rows carry the document lengths TRL's packer leaves out.
    halo_columns = ["seq_lengths"] if strategy == "wrapped" else []
    parallel_trl = pack_dataset(documents, _SEQ_LENGTH, strategy, map_kwargs={**uncached, "num_proc": 3})
    assert _rows(parallel_trl.remove_columns("attention_mask")) != _rows(reference), (
        "control: the input must be batch-boundary sensitive"
    )

    for num_proc in (1, 2, 3):
        monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / f"cache-{strategy}-{num_proc}"))
        packed = coordinated_pack(documents, _SEQ_LENGTH, strategy, num_proc=num_proc)
        assert "attention_mask" not in packed.column_names, f"{strategy}: packed rows store an all-ones mask"
        trl_columns = packed.remove_columns(halo_columns)
        assert _rows(trl_columns) == _rows(reference), f"{strategy} at num_proc={num_proc} packed other rows than TRL"
        assert trl_columns.features == reference.features, f"{strategy} at num_proc={num_proc}: {packed.features}"
        assert packed.format["type"] == reference.format["type"], f"{strategy} at num_proc={num_proc}: {packed.format}"


def test_wrapped_rows_carry_the_lengths_of_their_documents(documents, tmp_path, monkeypatch):
    """Each row's ``seq_lengths`` sum to its length and cut the row exactly where its source documents end, so the
    packing collator isolates them."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    packed = _rows(coordinated_pack(documents, _SEQ_LENGTH, "wrapped", num_proc=2))
    row_lengths = packed["seq_lengths"]
    assert [sum(pieces) for pieces in row_lengths] == [len(ids) for ids in packed["input_ids"]]
    assert all(length > 0 for pieces in row_lengths for length in pieces), "an empty document became a piece"
    assert any(len(pieces) > 1 for pieces in row_lengths), "control: the input must hold several documents a row"

    # The first source batch fills the first rows: their boundaries are its document ends and the row edges.
    first_batch = [len(ids) for ids in _rows(documents)["input_ids"][:1000]]
    full_rows = sum(first_batch) // _SEQ_LENGTH
    consumed = full_rows * _SEQ_LENGTH
    boundaries = {
        row_start + end
        for row_start, pieces in zip(range(0, consumed, _SEQ_LENGTH), row_lengths[:full_rows], strict=True)
        for end in np.cumsum(pieces).tolist()
    }
    document_ends = {end for end in np.cumsum(first_batch).tolist() if 0 < end <= consumed}
    assert boundaries == document_ends | set(range(_SEQ_LENGTH, consumed + 1, _SEQ_LENGTH)), "pieces cut elsewhere"


def test_a_follower_at_another_worker_count_reads_the_writers_cache(documents, tmp_path):
    """The load rank's pack at 3 workers is what a follower at 1 or 2 workers loads: no new cache file."""
    cache = tmp_path / "cache"
    written = coordinated_pack(documents, _SEQ_LENGTH, "bfd_split", num_proc=3)
    files = set(os.listdir(cache))
    for num_proc in (1, 2):
        follower = coordinated_pack(documents, _SEQ_LENGTH, "bfd_split", num_proc=num_proc)
        assert set(os.listdir(cache)) == files, f"num_proc={num_proc} repacked: {set(os.listdir(cache)) - files}"
        assert _rows(follower) == _rows(written)
        assert rank_stable_dataset_id(follower) == rank_stable_dataset_id(written)


def test_a_cached_pack_that_stored_the_mask_is_not_served(documents, tmp_path):
    """The shared cache holds what a pack that stored the ``attention_mask`` wrote for this input, under that pack's
    name (no column-set term): the pack writes its own rows rather than serve that layout."""
    cache = tmp_path / "cache"
    os.makedirs(cache)
    stored_mask = (
        cache / f"packed_bfd_{_SEQ_LENGTH}_{rank_stable_dataset_id(documents)}_train_{_RENDER_LIBRARY_VERSIONS}.arrow"
    )
    pack_dataset(documents, _SEQ_LENGTH, "bfd", map_kwargs={"cache_file_name": str(stored_mask)})
    assert stored_mask.exists(), "control: the mask-storing pack must be in the cache"

    packed = coordinated_pack(documents, _SEQ_LENGTH, "bfd", num_proc=1)

    assert "attention_mask" not in packed.column_names, "served a cached pack that stored the mask"
    reference = pack_dataset(documents, _SEQ_LENGTH, "bfd", map_kwargs={"keep_in_memory": True})
    assert _rows(packed) == _rows(reference.remove_columns("attention_mask"))


def test_an_empty_split_is_refused_by_name(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    empty = Dataset.from_dict({"input_ids": [[1, 2]], "attention_mask": [[1, 1]]}).select([])
    with pytest.raises(ValueError, match="Cannot pack the eval split: it has no rows"):
        coordinated_pack(empty, _SEQ_LENGTH, "wrapped", split="eval", num_proc=2)


def test_the_pack_runs_exactly_the_strategies_a_bake_accepts():
    assert sorted(_TRL_PACKERS) == sorted(get_args(_PackingStrategy))


def test_an_unknown_strategy_is_refused_by_name(documents):
    with pytest.raises(ValueError, match="best_fit"):
        coordinated_pack(documents, _SEQ_LENGTH, "best_fit")


@pytest.mark.parametrize("overflow", ["truncate", "split"])
@pytest.mark.parametrize("elem_type", [pa.int32(), pa.int64()])
def test_pack_bfd_matches_trl_across_edges_and_offsets(overflow: str, elem_type: pa.DataType) -> None:
    """Fast BFD matches TRL bit-for-bit across overflows, ties, exact seq_length, slices and value offsets."""
    seq_length = 4
    rows_ids = [[], [3, 3, 3], [5, 5, 5], [4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13], [8], [9, 10], []]
    rows_lbl = [[-1 if v == 4 else v for v in r] for r in rows_ids]
    base_tbl = pa.table(
        {
            "input_ids": pa.array(rows_ids, type=pa.list_(elem_type)),
            "labels": pa.array(rows_lbl, type=pa.list_(elem_type)),
        }
    )
    fast = pack_bfd(base_tbl, seq_length=seq_length, on_seq_length_overflow=overflow)
    ref = _pack_bfd(base_tbl, seq_length=seq_length, on_seq_length_overflow=overflow)
    assert fast.schema.equals(ref.schema), f"{fast.schema} vs {ref.schema}"
    assert fast.to_pylist() == ref.to_pylist()

    # Non-zero col.offset and non-zero col.values.offset.
    sliced_vals = pa.array([99, 98, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], type=elem_type).slice(2)
    off_arr = pa.ListArray.from_arrays([0, 2, 2, 9, 12], sliced_vals).slice(1, 3)
    sliced_tbl = pa.table({"input_ids": off_arr, "labels": off_arr})
    fast_sl = pack_bfd(sliced_tbl, seq_length=seq_length, on_seq_length_overflow=overflow)
    ref_sl = _pack_bfd(sliced_tbl, seq_length=seq_length, on_seq_length_overflow=overflow)
    assert fast_sl.schema.equals(ref_sl.schema)
    assert fast_sl.to_pylist() == ref_sl.to_pylist()

    # Chunked table across multiple batches + seq_length == 1 boundary.
    chunked = pa.concat_tables([base_tbl.slice(0, 4), base_tbl.slice(4, 4)])
    assert (
        pack_bfd(chunked, seq_length=1, on_seq_length_overflow=overflow).to_pylist()
        == _pack_bfd(chunked, seq_length=1, on_seq_length_overflow=overflow).to_pylist()
    )


@pytest.mark.parametrize("overflow", ["truncate", "split"])
def test_pack_bfd_large_list_and_empty_inputs(overflow: str) -> None:
    """``large_list`` emits ``list<int64>`` seq_lengths like TRL; empty/all-empty tables keep the packed schema."""
    ll_tbl = pa.table({"input_ids": pa.array([[1, 2, 3], [4, 5, 6, 7, 8], [9]], type=pa.large_list(pa.int32()))})
    fast_ll = pack_bfd(ll_tbl, seq_length=4, on_seq_length_overflow=overflow)
    ref_ll = _pack_bfd(ll_tbl, seq_length=4, on_seq_length_overflow=overflow)
    assert fast_ll.schema.field("seq_lengths").type == pa.list_(pa.int64())
    assert fast_ll.schema.equals(ref_ll.schema)
    assert fast_ll.to_pylist() == ref_ll.to_pylist()

    for empty in (ll_tbl.slice(0, 0), pa.table({"input_ids": pa.array([[], []], type=pa.large_list(pa.int32()))})):
        out = pack_bfd(empty, seq_length=4, on_seq_length_overflow=overflow)
        assert out.num_rows == 0
        assert out.schema.equals(fast_ll.schema)


def test_pack_bfd_fallback_and_validation_errors() -> None:
    """Nullable or non-numeric columns fall back to TRL; bad args or columns fail loud."""
    nullable = pa.table({"input_ids": pa.array([[1, 2], None, [3, None]], type=pa.list_(pa.int32()))})
    assert (
        pack_bfd(nullable, seq_length=4, on_seq_length_overflow="truncate").to_pylist()
        == _pack_bfd(nullable, seq_length=4, on_seq_length_overflow="truncate").to_pylist()
    )

    str_tbl = pa.table({"input_ids": pa.array([["a", "b"], ["c"]], type=pa.list_(pa.string()))})
    assert (
        pack_bfd(str_tbl, seq_length=2, on_seq_length_overflow="split").to_pylist()
        == _pack_bfd(str_tbl, seq_length=2, on_seq_length_overflow="split").to_pylist()
    )

    valid = pa.table({"input_ids": pa.array([[1, 2]], type=pa.list_(pa.int32()))})
    with pytest.raises(ValueError, match="on_seq_length_overflow"):
        pack_bfd(valid, seq_length=4, on_seq_length_overflow="drop")
    with pytest.raises(ValueError, match="seq_length"):
        pack_bfd(valid, seq_length=0)
    with pytest.raises(ValueError, match="at least one column"):
        pack_bfd(pa.table({}), seq_length=4)
    with pytest.raises(TypeError, match="lists of lists"):
        pack_bfd(pa.table({"input_ids": pa.array([1, 2])}), seq_length=4)
    with pytest.raises(ValueError, match="same length"):
        pack_bfd(
            pa.table(
                {
                    "input_ids": pa.array([[1, 2]], pa.list_(pa.int32())),
                    "labels": pa.array([[1]], pa.list_(pa.int32())),
                }
            ),
            seq_length=4,
        )


def test_coordinated_pack_preserves_selected_indices(documents, tmp_path, monkeypatch) -> None:
    """A ``Dataset.select`` holds an ``_indices`` mapping that direct table slicing must never bypass."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache-selected"))
    selected = documents.select(list(range(0, len(documents), 3)))
    assert selected._indices is not None
    packed = coordinated_pack(selected, _SEQ_LENGTH, "bfd_split", num_proc=2)
    ref = pack_dataset(selected, _SEQ_LENGTH, "bfd_split", map_kwargs={"keep_in_memory": True}).remove_columns(
        "attention_mask"
    )
    assert _rows(packed) == _rows(ref)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
