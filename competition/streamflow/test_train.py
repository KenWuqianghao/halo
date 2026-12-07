"""The training wrapper refuses held-out data before launching Halo."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from competition.streamflow.train import resolve_training_data


def test_local_training_rejects_a_single_held_out_row(tmp_path):
    path = tmp_path / "mixed.parquet"
    pq.write_table(pa.table({"split": ["train", "train", "test"]}), path)
    with pytest.raises(ValueError, match="only train rows"):
        resolve_training_data(str(path))


def test_remote_training_pins_the_train_split():
    assert resolve_training_data("participant/charts") == "participant/charts@train"
    assert resolve_training_data("participant/charts@train") == "participant/charts@train"
    with pytest.raises(ValueError, match="train split"):
        resolve_training_data("participant/charts@dev")
