"""The rows a row map emits for a dropped row, the predicate dropping them, and the report of what a filter dropped."""

import logging
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, DatasetDict

from halo.runtime.ranks import is_local_main_process

logger = logging.getLogger(__name__)

# The dropped share of a corpus past which the drop is a likely config bug, reported as a WARNING.
_HIGH_REJECTION_WARN_FRACTION = 0.5


def build_rejection_row(tokenizer=None, **tokenizer_kwargs) -> dict[str, list]:
    """The typed row a tokenizing map emits for a dropped row, each column a one-element list of the real type. Never
    ``None`` or ``[]``: a worker whose first batch is all rejected would infer a ``null`` column and fail casting the
    real batches. :func:`find_valid_rows` drops it on the ``[0]`` attention mask."""
    if tokenizer is None:
        return {"input_ids": [0], "attention_mask": [0]}
    sample = tokenizer("sample", **tokenizer_kwargs)
    return {key: [0] if key == "attention_mask" else (list(values[:1]) or [0]) for key, values in sample.items()}


def _blank_text(content: Any) -> Any:
    """``content`` with its text emptied, in its own shape; a non-text part stays content-bearing, so is refused."""
    if not isinstance(content, list):
        return ""
    if any(part.get("type") != "text" for part in content):
        raise ValueError(f"Only text content can be blanked, got parts of type {[p.get('type') for p in content]}.")
    return [{**part, "text": ""} for part in content]


def blank_conversation(messages: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """``messages`` with all text blanked, or one blank user turn. Keys and shapes stay, matching the Arrow struct."""
    if not messages:
        return [{"role": "user", "content": ""}]
    return [{**message, "content": _blank_text(message.get("content"))} for message in messages]


def is_content_bearing(value: Any) -> bool:
    """Not ``None``, a blank string or an empty list; a message or text-part list only when some text is non-blank."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        if not value:
            return False
        if all(isinstance(item, dict) and ("role" in item or "content" in item) for item in value):
            return any(is_content_bearing(item.get("content")) for item in value)
        if all(isinstance(item, dict) and item.get("type") == "text" for item in value):
            return any(is_content_bearing(item.get("text")) for item in value)
    return True


def _is_integer_list(array: pa.Array) -> bool:
    kind = array.type
    return (pa.types.is_list(kind) or pa.types.is_large_list(kind)) and pa.types.is_integer(kind.value_type)


def _rows_holding_nonzero(lists: pa.Array) -> np.ndarray:
    """One bool per row of an integer-list column: some value is nonzero."""
    hits = np.zeros(len(lists), dtype=bool)
    values = pc.fill_null(pc.list_flatten(lists), 0).to_numpy(zero_copy_only=False)
    rows = pc.list_parent_indices(lists).to_numpy(zero_copy_only=False)
    hits[rows[values != 0]] = True
    return hits


def find_valid_rows(batch: pa.Table, filter_field: str = "input_ids") -> np.ndarray:
    """One bool per row of an Arrow batch: a content-bearing ``filter_field`` (:func:`is_content_bearing`) and an
    ``attention_mask``, where present, that is not all zero. Token-id lists are judged in Arrow, so no id becomes a
    Python object; any other column is judged row by row."""
    column = batch.column(filter_field).combine_chunks()
    if _is_integer_list(column):
        valid = pc.fill_null(pc.list_value_length(column), 0).to_numpy(zero_copy_only=False) > 0
    else:
        valid = np.fromiter(map(is_content_bearing, column.to_pylist()), dtype=bool, count=len(column))
    if "attention_mask" in batch.column_names:
        mask = batch.column("attention_mask").combine_chunks()
        if _is_integer_list(mask):
            kept = mask.is_null().to_numpy(zero_copy_only=False)
            kept |= _rows_holding_nonzero(mask)
        elif pa.types.is_null(mask.type):
            kept = np.ones(len(mask), dtype=bool)
        else:
            # Preserve per-row any() semantics on non-integer-list masks and fail loud on non-iterables.
            kept = np.fromiter(
                (entry is None or any(entry) for entry in mask.to_pylist()),
                dtype=bool,
                count=len(mask),
            )
        valid &= kept
    return valid


def dataset_total_size(dataset: Dataset | DatasetDict) -> int:
    if isinstance(dataset, Dataset):
        return len(dataset)
    return sum(len(ds) for ds in dataset.values())


def report_rejected_rows(original_size: int, kept_size: int, context: str) -> None:
    """A WARNING past :data:`_HIGH_REJECTION_WARN_FRACTION`, as a vanishing corpus is a config bug; INFO below."""
    if not is_local_main_process():
        return
    rejected = original_size - kept_size
    fraction = rejected / original_size if original_size > 0 else 0.0
    message = f"Filtered out {rejected}/{original_size} examples ({100 * fraction:.1f}%) rejected during {context}"
    if fraction >= _HIGH_REJECTION_WARN_FRACTION:
        logger.warning(
            f"{message}. A rejection rate this high usually means a config bug — an "
            f"assistant_message_template that never matches the rendered turns, a wrong "
            f"conversation/text field, or a max_length below the typical sequence length."
        )
    else:
        logger.info(message)
