#!/usr/bin/env python
"""``coordinated_balanced_arrow_map`` splits the work by row weight where ``datasets`` splits by row count, and writes
the rows a plain map writes, in order, at any worker count."""

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from datasets import Dataset

from halo.data.pipeline.coordinated_map import balance_row_runs, coordinated_balanced_arrow_map
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from tests.common.models import QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer


@pytest.fixture(autouse=True)
def _isolated_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))


def _doubled(batch: pa.Table) -> pa.Table:
    return pa.table({"y": pc.multiply(batch.column("x"), 2)})


def test_each_worker_gets_as_many_short_runs_holding_an_equal_share_of_the_weight():
    weights = np.random.default_rng(0).pareto(1.5, 50_000) * 1000
    bounds = balance_row_runs(weights, workers=16, run_rows=1000)

    runs = np.diff(bounds)
    assert bounds[0] == 0 and bounds[-1] == len(weights)
    assert runs.min() >= 0 and runs.max() <= 1000
    assert len(runs) % 16 == 0
    per_worker = len(runs) // 16
    shares = [(weights[bounds[i * per_worker] : bounds[(i + 1) * per_worker]] + 1).sum() for i in range(16)]
    assert max(shares) / np.mean(shares) < 1.05


@pytest.mark.parametrize("num_proc", [1, 4])
def test_the_rows_keep_their_order_at_any_worker_count(num_proc):
    rows = Dataset.from_dict({"x": list(range(5000))})
    weights = np.where(np.arange(5000) < 100, 10_000, 1)

    mapped = coordinated_balanced_arrow_map(rows, _doubled, weights, desc="double", num_proc=num_proc)

    assert mapped.column_names == ["y"]
    assert mapped["y"] == [2 * x for x in range(5000)]


def test_balance_row_runs_handles_empty_weights_and_rejects_invalid_args():
    assert np.array_equal(balance_row_runs(np.array([], dtype=np.float64), workers=4, run_rows=1000), np.array([0]))
    with pytest.raises(ValueError, match="workers"):
        balance_row_runs(np.array([1.0]), workers=0, run_rows=1000)
    with pytest.raises(ValueError, match="run_rows"):
        balance_row_runs(np.array([1.0]), workers=1, run_rows=0)


@pytest.mark.parametrize("num_proc", [1, 4])
def test_empty_dataset_keeps_output_schema_at_any_worker_count(num_proc):
    empty = Dataset.from_dict({"x": [1, 2]}).select([])
    mapped = coordinated_balanced_arrow_map(
        empty, _doubled, np.array([], dtype=np.int64), desc="empty", num_proc=num_proc
    )
    assert len(mapped) == 0
    assert mapped.column_names == ["y"]


def test_text_tokenization_on_empty_dataset_returns_empty_with_schema():
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    empty_text = Dataset.from_dict({"text": ["hello"]}).select([])
    config = PreprocessingConfig(
        model_name_or_path=QWEN3_0_6B, mode="text", text_field="text", max_length=64, num_proc=4
    )
    tokenized = tokenize_dataset(empty_text, tokenizer, config, "train")
    assert len(tokenized) == 0
    assert tokenized.column_names == ["input_ids", "attention_mask"]


def test_workers_exceeding_rows_caps_runs_and_preserves_order():
    rows = Dataset.from_dict({"x": [10, 20, 30]})
    weights = np.array([5, 1, 2], dtype=np.int64)
    with pytest.raises(ValueError, match="weights length"):
        coordinated_balanced_arrow_map(rows, _doubled, np.array([1, 2]), desc="bad-weights", num_proc=4)
    mapped = coordinated_balanced_arrow_map(rows, _doubled, weights, desc="tiny", num_proc=8)
    assert mapped["y"] == [20, 40, 60]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
