"""Score coordinate-ordered chessboard piece placements and paired predictions."""

import argparse
import json
from collections import defaultdict
from itertools import batched, groupby
from pathlib import Path

BOARD_WIDTH = 8
BOARD_SQUARES = BOARD_WIDTH**2
PIECES = frozenset("PNBRQKpnbrqk")
EMPTY = "."


def _expand_board(text: str) -> tuple[str, ...]:
    ranks = text.strip().split("/")
    if len(ranks) != BOARD_WIDTH:
        raise ValueError("Piece placement must contain eight slash-separated ranks")
    board = []
    for rank in ranks:
        squares = []
        for symbol in rank:
            if symbol in PIECES:
                squares.append(symbol)
            elif symbol in "12345678":
                squares.extend(EMPTY * int(symbol))
            else:
                raise ValueError(f"Unexpected piece-placement character {symbol!r}")
        if len(squares) != BOARD_WIDTH:
            raise ValueError("Each rank must expand to eight squares")
        board.extend(squares)
    return tuple(board)


def canonicalize_piece_placement(text: str) -> str:
    """Normalize a bare FEN placement field by merging adjacent empty runs."""
    board = _expand_board(text)
    ranks = []
    for squares in batched(board, BOARD_WIDTH):
        ranks.append(
            "".join(str(sum(1 for _ in run)) if symbol == EMPTY else "".join(run) for symbol, run in groupby(squares))
        )
    return "/".join(ranks)


def score_board(piece_placement: str, text: str) -> dict:
    """Check the candidate in rank 8 to 1 and file a to h coordinates."""
    gold = _expand_board(piece_placement)
    occupied = sum(square != EMPTY for square in gold)
    try:
        answer = _expand_board(text)
    except ValueError:
        return {
            "parse": False,
            "exact": False,
            "squares_correct": 0,
            "occupied_correct": 0,
            "empty_correct": 0,
            "occupied_count": occupied,
        }

    matches = tuple(want == got for want, got in zip(gold, answer, strict=True))
    correct = sum(matches)
    empty_correct = sum(match and square == EMPTY for match, square in zip(matches, gold, strict=True))
    return {
        "parse": True,
        "exact": correct == BOARD_SQUARES,
        "squares_correct": correct,
        "occupied_correct": correct - empty_correct,
        "empty_correct": empty_correct,
        "occupied_count": occupied,
    }


def _index(rows: list[dict], kind: str) -> dict[str, dict]:
    by_id = {}
    for row in rows:
        case_id = row.get("id") if isinstance(row, dict) else None
        if not isinstance(case_id, str) or not case_id:
            raise ValueError(f"Each {kind} row needs a nonempty string ID")
        if case_id in by_id:
            raise ValueError(f"Duplicate {kind} ID {case_id!r}")
        by_id[case_id] = row
    return by_id


def _score_predictions(gold: dict[str, dict], predictions: list[dict], kind: str) -> dict[str, dict]:
    by_id = _index(predictions, kind)
    missing = gold.keys() - by_id.keys()
    extra = by_id.keys() - gold.keys()
    if missing or extra:
        raise ValueError(f"{kind} IDs differ from gold IDs (missing {sorted(missing)}, extra {sorted(extra)})")
    scored = {}
    for case_id, row in gold.items():
        text = by_id[case_id].get("text")
        if not isinstance(text, str):
            raise ValueError(f"Each {kind} row needs string text (ID {case_id!r})")
        try:
            scored[case_id] = score_board(row["piece_placement"], text)
        except ValueError as error:
            raise ValueError(f"Invalid gold piece placement for ID {case_id!r}: {error}") from error
    return scored


def _accuracy(correct: int, count: int) -> dict:
    return {"correct": correct, "count": count, "rate": correct / count if count else None}


def _summarize(results: dict[str, dict], ids: list[str]) -> dict:
    count = len(ids)
    boards = [results[case_id] for case_id in ids]
    parsed = sum(board["parse"] for board in boards)
    exact = sum(board["exact"] for board in boards)
    occupied = sum(board["occupied_count"] for board in boards)
    squares = BOARD_SQUARES * count
    return {
        "count": count,
        "parse": {"correct": parsed, "rate": parsed / count},
        "exact": {"correct": exact, "rate": exact / count},
        "squares": _accuracy(sum(board["squares_correct"] for board in boards), squares),
        "occupied": _accuracy(sum(board["occupied_correct"] for board in boards), occupied),
        "empty": _accuracy(sum(board["empty_correct"] for board in boards), squares - occupied),
    }


def _paired(base: dict[str, dict], candidate: dict[str, dict], ids: list[str]) -> dict:
    before_after = [(base[case_id]["exact"], candidate[case_id]["exact"]) for case_id in ids]
    wrong_to_right = before_after.count((False, True))
    right_to_wrong = before_after.count((True, False))
    delta = wrong_to_right - right_to_wrong
    return {
        "count": len(ids),
        "wrong_to_right": wrong_to_right,
        "right_to_wrong": right_to_wrong,
        "both_right": before_after.count((True, True)),
        "both_wrong": before_after.count((False, False)),
        "net_correct_delta": delta,
        "rate_delta": delta / len(ids),
    }


def score_run(rows: list[dict], predictions: list[dict], base_predictions: list[dict] | None = None) -> dict:
    """Score both arms against identical gold IDs and report style and orientation breakdowns."""
    gold = _index(rows, "gold")
    if not gold:
        raise ValueError("No gold rows to score")
    groups = defaultdict(list)
    orientations = defaultdict(list)
    for case_id, row in gold.items():
        if (
            not isinstance(row.get("piece_placement"), str)
            or not isinstance(row.get("group"), str)
            or not row["group"]
            or row.get("orientation") not in ("white", "black")
        ):
            raise ValueError(f"Invalid gold piece placement, group or orientation for ID {case_id!r}")
        groups[row["group"]].append(case_id)
        orientations[row["orientation"]].append(case_id)
    ids = list(gold)
    groups = dict(sorted(groups.items()))
    orientations = dict(sorted(orientations.items()))
    candidate = _score_predictions(gold, predictions, "candidate prediction")

    def summarize(results: dict[str, dict]) -> dict:
        return {
            "overall": _summarize(results, ids),
            "groups": {group: _summarize(results, members) for group, members in groups.items()},
            "orientations": {
                orientation: _summarize(results, members) for orientation, members in orientations.items()
            },
        }

    report = {
        "candidate": summarize(candidate),
        "cases": [
            {
                "id": case_id,
                "group": row["group"],
                "orientation": row["orientation"],
                "candidate": candidate[case_id],
            }
            for case_id, row in gold.items()
        ],
    }
    if base_predictions is not None:
        base = _score_predictions(gold, base_predictions, "base prediction")
        report["base"] = summarize(base)
        report["paired"] = {
            "overall": _paired(base, candidate, ids),
            "groups": {group: _paired(base, candidate, members) for group, members in groups.items()},
            "orientations": {
                orientation: _paired(base, candidate, members) for orientation, members in orientations.items()
            },
        }
        for case in report["cases"]:
            case["base"] = base[case["id"]]
    return report


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                rows.append(json.loads(line, object_pairs_hook=_unique_object))
            except (ValueError, RecursionError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Frozen chessboard JSONL")
    parser.add_argument("--predictions", type=Path, required=True, help="Candidate predictions JSONL with id and text")
    parser.add_argument("--base", type=Path, help="Base predictions JSONL with id and text")
    parser.add_argument("--output", type=Path, help="New JSON report path (defaults to standard output)")
    args = parser.parse_args()
    try:
        report = score_run(
            load_jsonl(args.data),
            load_jsonl(args.predictions),
            None if args.base is None else load_jsonl(args.base),
        )
        serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output is None:
            print(serialized, end="")  # noqa: T201
        else:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(serialized)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
