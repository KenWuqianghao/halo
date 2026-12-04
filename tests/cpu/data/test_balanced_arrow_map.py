#!/usr/bin/env python
"""``coordinated_balanced_arrow_map`` splits the work by row weight where ``datasets`` splits by row count, and writes
the rows a plain map writes, in order, at any worker count."""

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from datasets import Dataset

from halo.data.pipeline.coordinated_map import balance_row_runs, coordinated_balanced_arrow_map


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
