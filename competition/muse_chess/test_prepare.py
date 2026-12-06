import sys

import numpy as np
import pytest

from competition.muse_chess.prepare import board_for_orientation, decode_placement, nearest_position, prepare


def test_black_orientation_rotates_pieces_and_both_legends():
    board = decode_placement("k7/8/8/8/8/8/8/7K")
    white, white_files, white_ranks = board_for_orientation(board, "white")
    black, black_files, black_ranks = board_for_orientation(board, "black")
    assert chr(white[0]) == "k"
    assert chr(black[0]) == "K"
    assert (white_files, white_ranks) == ("abcdefgh", "87654321")
    assert (black_files, black_ranks) == ("hgfedcba", "12345678")


def test_near_duplicate_detection_catches_rotated_position():
    first = decode_placement("k7/8/6b1/8/8/8/8/7K")
    rotated = first[::-1].copy()
    rotated[8] = ord("P")
    assert nearest_position(rotated, np.array([first])) == 1


def test_prepare_reports_missing_renderer_before_fetching_assets(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "resvg_py", None)
    monkeypatch.setattr("competition.muse_chess.prepare._download", lambda url: pytest.fail(f"Fetched {url}"))
    output = tmp_path / "boards"

    with pytest.raises(ModuleNotFoundError, match="Rendering chess sprites requires resvg-py"):
        prepare(tmp_path / "shard.parquet", output)

    assert not output.exists()
