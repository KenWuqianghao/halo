"""Render paired threshold controls from the frozen primary test source windows."""

import argparse
import hashlib
import json
import logging
from collections import defaultdict
from datetime import date
from itertools import islice, zip_longest
from pathlib import Path
from typing import NamedTuple

import datasets

from competition.streamflow.dataset import FEATURES, SPLITS, Site, answer_for_task, build_chart_row

logger = logging.getLogger(__name__)

CONTROL_FEATURES = datasets.Features(
    {**FEATURES, "pair_id": datasets.Value("string"), "origin_id": datasets.Value("string")}
)
ORIGIN_COLUMNS = ("id", "site_id", "window_start", "window_end", "source_values_json", "hidden_dates")
TASK = "above_threshold"


class PairWindow(NamedTuple):
    origin_id: str
    site: Site
    dates: list[date]
    values: list[float | None]
    visible: list[float | None]
    query_date: date
    thresholds: tuple[float, float]


def _digest(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def _pair_window(origin: dict, site: Site) -> PairWindow | None:
    frozen = json.loads(origin["source_values_json"])
    days = sorted(frozen)
    if not days or days[0] != origin["window_start"] or days[-1] != origin["window_end"]:
        raise ValueError(f"{origin['id']} has inconsistent source window dates")
    dates = [date.fromisoformat(day) for day in days]
    values = [frozen[day] for day in days]
    hidden = set(origin["hidden_dates"])
    visible = [None if day in hidden else frozen[day] for day in days]
    plotted = [value for value in visible if value is not None]
    if not plotted:
        return None
    minimum, maximum = min(plotted), max(plotted)
    spread = maximum - minimum
    distance = 0.12 * spread
    candidates = []
    for day, value in zip(dates, visible, strict=True):
        if value is None:
            continue
        lower, upper = round(value - distance, 2), round(value + distance, 2)
        # Keeping both thresholds inside the visible extrema preserves the renderer's axis limits.
        if minimum < lower < value < upper < maximum and min(value - lower, upper - value) >= 0.10 * spread:
            candidates.append((day, lower, upper))
    if not candidates:
        return None
    query_date, lower, upper = min(candidates, key=lambda item: _digest(f"query/{origin['id']}/{item[0]}"))
    return PairWindow(origin["id"], site, dates, values, visible, query_date, (lower, upper))


def build_controls(primary: datasets.Dataset, *, pairs: int = 24) -> datasets.Dataset:
    """Make an answer-flipping pair per distinct test window without loading its original image."""
    if pairs <= 0:
        raise ValueError("The pair count must be positive")
    if set(primary["split"]) != {"test"}:
        raise ValueError("Controls require source windows from the primary test split")
    split = SPLITS["test"]
    sites = {f"USGS-{site.id}": site for site in split.sites}
    groups = defaultdict(list)
    seen = set()
    source = primary.select_columns(list(ORIGIN_COLUMNS))
    for origin in sorted(source, key=lambda row: _digest(f"window/{row['id']}")):
        site_id = origin["site_id"]
        key = (site_id, origin["window_start"], origin["window_end"])
        if site_id not in sites or key in seen:
            raise ValueError(f"Unexpected or repeated held-out source window: {key}")
        seen.add(key)
        window = _pair_window(origin, sites[site_id])
        if window is not None:
            groups[site_id].append(window)

    interleaved = zip_longest(*(groups[site] for site in sorted(groups)))
    eligible = (window for group in interleaved for window in group if window is not None)
    selected = list(islice(eligible, pairs))
    if len(selected) != pairs:
        raise ValueError(f"Found {len(selected)} eligible held-out windows for {pairs} requested pairs")

    rows = []
    for window in selected:
        pair_id = f"threshold-pair-{_digest(f'pair/{window.origin_id}')[:20]}"
        for threshold in window.thresholds:
            row_id = f"{pair_id}-{_digest(f'member/{pair_id}/{threshold}')[:12]}"
            answer = answer_for_task(
                TASK, window.dates, window.visible, threshold=threshold, query_date=window.query_date
            )
            case = (window.visible, threshold, window.query_date, answer)
            row = build_chart_row(split, window.site, row_id, window.dates, window.values, TASK, case)
            rows.append(row | {"pair_id": pair_id, "origin_id": window.origin_id})
    rows.sort(key=lambda row: _digest(f"control-presentation/{row['id']}"))
    return datasets.Dataset.from_list(rows, features=CONTROL_FEATURES)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Frozen primary test Parquet used as source")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=24)
    args = parser.parse_args()
    if args.data.resolve() == args.output.resolve():
        parser.error("--output must differ from the frozen primary test Parquet")
    if args.pairs <= 0:
        parser.error("--pairs must be positive")

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rows = build_controls(datasets.Dataset.from_parquet(str(args.data)), pairs=args.pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(args.output)
    logger.info("Wrote %d pairs (%d rows) using frozen test source windows to %s", args.pairs, len(rows), args.output)


if __name__ == "__main__":
    main()
