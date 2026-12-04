"""Vectorized NumPy and Arrow best-fit-decreasing sequence packer matching TRL's ``_pack_bfd``."""

from collections import deque

import numpy as np
import pyarrow as pa
from trl.data_utils import _pack_bfd as _trl_pack_bfd

_OVERFLOW_MODES = frozenset({"truncate", "split"})


def _seq_lengths_type(first_col_type: pa.DataType) -> pa.DataType:
    """TRL derives ``seq_lengths`` via ``pc.list_value_length(col0)`` (``int64`` for ``large_list``, else ``int32``)."""
    return pa.list_(pa.int64() if pa.types.is_large_list(first_col_type) else pa.int32())


def _is_numeric_scalar(dtype: pa.DataType) -> bool:
    return pa.types.is_integer(dtype) or pa.types.is_floating(dtype)


def _check_packable_columns(columns: list[pa.ChunkedArray] | list[pa.Array]) -> None:
    if not columns:
        raise ValueError("Packing requires at least one column.")
    for col in columns:
        if not (pa.types.is_list(col.type) or pa.types.is_large_list(col.type)):
            raise TypeError("Packing requires all columns to be lists of lists.")


def _empty_packed_table(examples: pa.Table) -> pa.Table:
    _check_packable_columns(examples.columns)
    empty_cols = [pa.array([], type=col.type) for col in examples.columns]
    seq_arr = pa.array([], type=_seq_lengths_type(examples.columns[0].type))
    return pa.Table.from_arrays([*empty_cols, seq_arr], names=[*examples.column_names, "seq_lengths"])


def _can_fast_pack(cols: list[pa.Array]) -> bool:
    """False when nulls, non-numeric values, mixed list widths or mismatched offsets need TRL's fallback."""
    col0 = cols[0]
    first_is_large = pa.types.is_large_list(col0.type)
    first_offsets = col0.offsets
    for idx, col in enumerate(cols):
        if col.null_count > 0 or col.values.null_count > 0 or not _is_numeric_scalar(col.values.type):
            return False
        if idx > 0 and (pa.types.is_large_list(col.type) != first_is_large or not col.offsets.equals(first_offsets)):
            return False
    return True


def _expand_spans(
    lengths: np.ndarray, seq_length: int, on_seq_length_overflow: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Non-empty document row indices, intra-row token offsets and clamped/split segment lengths."""
    keep = np.flatnonzero(lengths > 0)
    if len(keep) == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty
    kept_lens = lengths[keep]
    if on_seq_length_overflow == "truncate" or int(kept_lens.max()) <= seq_length:
        return keep, np.zeros(len(keep), dtype=np.int64), np.minimum(kept_lens, seq_length)

    n_frags = (kept_lens + (seq_length - 1)) // seq_length
    span_rows = np.repeat(keep, n_frags)
    frag_starts = np.empty(len(keep), dtype=np.int64)
    frag_starts[0] = 0
    if len(keep) > 1:
        np.cumsum(n_frags[:-1], out=frag_starts[1:])
    within_doc = np.arange(len(span_rows), dtype=np.int64) - np.repeat(frag_starts, n_frags)
    span_rels = within_doc * seq_length
    span_lens = np.minimum(seq_length, np.repeat(kept_lens, n_frags) - span_rels)
    return span_rows, span_rels, span_lens


def _bfd_bin_pack(span_lens: np.ndarray, seq_length: int) -> tuple[list[list[int]], list[int]]:
    """Best-fit decreasing with a flat max-segment tree matching TRL's ``_SegmentTree`` and FIFO tie-breaks."""
    order = np.argsort(-span_lens, kind="stable")
    half = 1 << (seq_length - 1).bit_length()
    tree = [0] * (2 * half)
    node = half + seq_length - 1
    while node >= 1:
        if node < half:
            left, right = tree[node << 1], tree[(node << 1) + 1]
            tree[node] = left if left >= right else right
        else:
            tree[node] = seq_length
        node >>= 1

    queues: list[deque[int] | None] = [None] * (seq_length + 1)
    bin_ids: list[list[int]] = []
    bin_lens: list[int] = []

    for length, idx in zip(span_lens[order].tolist(), order.tolist(), strict=True):
        cur = 1
        while cur < half:
            lc = cur << 1
            cur = lc if tree[lc] >= length else lc + 1
        space = tree[cur]

        if space < seq_length:
            q = queues[space]
            bin_idx = q.popleft()
            if not q:
                k = half + space - 1
                tree[k] = 0
                while k > 1:
                    k >>= 1
                    left, right = tree[k << 1], tree[(k << 1) + 1]
                    tree[k] = left if left >= right else right
        else:
            bin_idx = len(bin_ids)
            bin_ids.append([])
            bin_lens.append(0)

        bin_ids[bin_idx].append(idx)
        bin_lens[bin_idx] += length
        new_space = space - length
        if new_space > 0:
            nq = queues[new_space]
            if nq is None:
                nq = deque()
                queues[new_space] = nq
            was_empty = not nq
            nq.append(bin_idx)
            if was_empty:
                k = half + new_space - 1
                tree[k] = new_space
                while k > 1:
                    k >>= 1
                    left, right = tree[k << 1], tree[(k << 1) + 1]
                    tree[k] = left if left >= right else right

    return bin_ids, bin_lens


def pack_bfd(examples: pa.Table, seq_length: int, on_seq_length_overflow: str = "truncate") -> pa.Table:
    """Pack sequence columns in ``examples`` with best-fit decreasing, matching ``trl.data_utils._pack_bfd``."""
    if on_seq_length_overflow not in _OVERFLOW_MODES:
        raise ValueError(f"Invalid `on_seq_length_overflow`: {on_seq_length_overflow}. Use 'truncate' or 'split'.")
    if seq_length <= 0:
        raise ValueError(f"seq_length must be positive, got {seq_length}.")
    _check_packable_columns(examples.columns)
    if examples.num_rows == 0:
        return _empty_packed_table(examples)

    cols = [col.chunks[0] if col.num_chunks == 1 else col.combine_chunks() for col in examples.columns]
    if not _can_fast_pack(cols):
        # Convert non-pa.Table wrappers (e.g. ConcatenationTable) only on the rare fallback path.
        table = examples if isinstance(examples, pa.Table) else pa.Table.from_arrays(cols, names=examples.column_names)
        return _trl_pack_bfd(table, seq_length, on_seq_length_overflow=on_seq_length_overflow)

    col0 = cols[0]
    offs0 = np.asarray(col0.offsets, dtype=np.int64)
    lengths = offs0[1:] - offs0[:-1]
    span_rows, span_rels, span_lens = _expand_spans(lengths, seq_length, on_seq_length_overflow)
    if len(span_lens) == 0:
        return _empty_packed_table(examples)

    bin_ids, bin_lens = _bfd_bin_pack(span_lens, seq_length)
    flat_spans = np.array([span_idx for b in bin_ids for span_idx in b], dtype=np.intp)
    packed_lens = span_lens[flat_spans]
    src_starts = (offs0[span_rows[flat_spans]] + span_rels[flat_spans]).tolist()

    dst_starts = np.empty(len(packed_lens) + 1, dtype=np.int64)
    dst_starts[0] = 0
    np.cumsum(packed_lens, out=dst_starts[1:])
    total_tokens = int(dst_starts[-1])

    lens_list = packed_lens.tolist()
    dst0 = dst_starts[:-1].tolist()
    dst1 = dst_starts[1:].tolist()

    is_large = pa.types.is_large_list(col0.type)
    list_cls = pa.LargeListArray if is_large else pa.ListArray
    tok_offs_dtype = np.int64 if is_large else np.int32
    tok_offs = np.empty(len(bin_lens) + 1, dtype=tok_offs_dtype)
    tok_offs[0] = 0
    np.cumsum(bin_lens, out=tok_offs[1:])

    out_cols = []
    for col in cols:
        src = np.asarray(col.values)
        dst = np.empty(total_tokens, dtype=src.dtype)
        for s0, slen, d0, d1 in zip(src_starts, lens_list, dst0, dst1, strict=True):
            dst[d0:d1] = src[s0 : s0 + slen]
        out_cols.append(list_cls.from_arrays(tok_offs, pa.array(dst, type=col.values.type)))

    seq_offs = np.empty(len(bin_ids) + 1, dtype=np.int32)
    seq_offs[0] = 0
    np.cumsum([len(b) for b in bin_ids], out=seq_offs[1:])
    seq_len_dtype = np.int64 if is_large else np.int32
    seq_arr = pa.ListArray.from_arrays(seq_offs, pa.array(packed_lens.astype(seq_len_dtype)))
    return pa.Table.from_arrays([*out_cols, seq_arr], names=[*examples.column_names, "seq_lengths"])
