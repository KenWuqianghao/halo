"""Build disjoint visual QA splits from USGS daily mean discharge."""

import argparse
import hashlib
import io
import json
import logging
import math
import random
from collections import Counter
from datetime import date, timedelta
from itertools import groupby, pairwise
from pathlib import Path
from time import sleep
from typing import NamedTuple, TypedDict
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import datasets
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

SOURCE = "https://api.waterdata.usgs.gov/ogcapi/v1/collections/daily/items"
WINDOW_DAYS = 12
DAY = timedelta(days=1)
CASE_QUOTAS = {
    ("above_threshold", "above"): 4,
    ("above_threshold", "below"): 4,
    ("above_threshold", "missing"): 2,
    ("longest_interval", "multi"): 7,
    ("longest_interval", "single"): 2,
    ("longest_interval", "tie"): 1,
    ("peak_date", "peak"): 10,
}
EVIDENCE = {
    "above_threshold": ('{"above":<boolean>}', "the requested date, whether the answer is true or false"),
    "longest_interval": (
        '{"start_date":"YYYY-MM-DD","end_date":"YYYY-MM-DD","duration_days":<integer>}',
        "the inclusive start and end dates in that order (one date for a one-day interval)",
    ),
    "peak_date": ('{"peak_date":"YYYY-MM-DD"}', "the peak date"),
}
PROMPTS = {
    "measurement-brief": {
        "above_threshold": "On {query_date}, is the daily flow strictly higher than the marked threshold?",
        "longest_interval": "Find the unique longest run of consecutive days with flow strictly above the threshold.",
        "peak_date": "Which day has the unique highest plotted daily flow?",
    },
    "station-log": {
        "above_threshold": "Check the station log for {query_date}. Does the plotted point sit above the dashed line?",
        "longest_interval": "Identify the longest uninterrupted spell whose daily markers all clear the reference line.",
        "peak_date": "Enter the date of the highest recorded marker in the station log, if there is just one.",
    },
    "chart-review": {
        "above_threshold": "A reviewer needs to know whether the marker for {query_date} exceeds the horizontal reference.",
        "longest_interval": "Report the longest continuous stretch of days that stay strictly higher than the reference.",
        "peak_date": "Read the date corresponding to the single tallest daily observation in this figure.",
    },
}
PALETTES = {
    "line": ("#f5faff", "#ffffff", "#1e3549", "#cadee9", "#155d81", "#a23922"),
    "stems": ("#fcf6ed", "#fffdf9", "#3c2d23", "#dfd0bc", "#9a451e", "#583998"),
    "diamonds": ("#f2f7f3", "#ffffff", "#213c32", "#cedfd4", "#14654c", "#a02d45"),
}
FEATURES = datasets.Features(
    {
        **dict.fromkeys(
            (
                "id",
                "task",
                "split",
                "target_json",
                "site_id",
                "site_name",
                "watershed_huc",
                "window_start",
                "window_end",
                "render_style",
                "prompt_family",
                "source_url",
                "source_values_json",
                "source_values_sha256",
                "query_date",
                "image_sha256",
            ),
            datasets.Value("string"),
        ),
        "image": datasets.Image(),
        "messages": datasets.List({"role": datasets.Value("string"), "content": datasets.Value("string")}),
        "hidden_dates": datasets.List(datasets.Value("string")),
        "threshold_cfs": datasets.Value("float64"),
    }
)


class Site(NamedTuple):
    id: str
    name: str
    watershed: str


class Split(NamedTuple):
    name: str
    start: date
    end: date
    sites: tuple[Site, ...]
    style: str
    prompt_family: str
    limit: int


class Answer(TypedDict):
    status: str
    answer: dict[str, str | bool | int] | None
    evidence_dates: list[str]


SPLITS = {
    "train": Split(
        "train",
        date(2000, 1, 1),
        date(2011, 12, 31),
        (
            Site("01463500", "Delaware River at Trenton, NJ", "020401050911"),
            Site("02037500", "James River near Richmond, VA", "020802050606"),
            Site("02335000", "Chattahoochee River near Norcross, GA", "03130001"),
            Site("09380000", "Colorado River at Lees Ferry, AZ", "140700061105"),
            Site("11467000", "Russian River near Guerneville, CA", "180101100903"),
            Site("01358000", "Hudson River at Green Island, NY", "020200031107"),
            Site("02236000", "St. Johns River near De Land, FL", "030801011701"),
        ),
        "line",
        "measurement-brief",
        1200,
    ),
    "dev": Split(
        "dev",
        date(2012, 1, 1),
        date(2016, 12, 31),
        (
            Site("01646500", "Potomac River at Little Falls, DC", "020700081005"),
            Site("08330000", "Rio Grande at Albuquerque, NM", "130202030303"),
            Site("11303500", "San Joaquin River near Vernalis, CA", "180400030202"),
        ),
        "stems",
        "station-log",
        180,
    ),
    "test": Split(
        "test",
        date(2017, 1, 1),
        date(2023, 12, 31),
        (
            Site("14105700", "Columbia River at The Dalles, OR", "170701050406"),
            Site("06214500", "Yellowstone River at Billings, MT", "100700041006"),
            Site("01570500", "Susquehanna River at Harrisburg, PA", "020503051011"),
            Site("01184000", "Connecticut River at Thompsonville, CT", "010802050105"),
        ),
        "diamonds",
        "chart-review",
        240,
    ),
}


def _source_url(site_id: str, start: date, end: date) -> str:
    query = {
        "monitoring_location_id": f"USGS-{site_id}",
        "parameter_code": "00060",
        "statistic_id": "00003",
        "time": f"{start}/{end}",
        "limit": 5000,
        "f": "json",
    }
    return f"{SOURCE}?{urlencode(query)}"


def parse_daily_values(site_id: str, features: list[dict]) -> dict[date, float]:
    """Read approved discharge in cubic feet per second, keyed by its observation date."""
    values = {}
    for feature in features:
        fields = feature["properties"]
        if (
            fields["monitoring_location_id"] != f"USGS-{site_id}"
            or fields["parameter_code"] != "00060"
            or fields["statistic_id"] != "00003"
            or fields["approval_status"] != "Approved"
            or fields["unit_of_measure"] != "ft^3/s"
            or fields["value"] in (None, "")
        ):
            continue
        day, flow = date.fromisoformat(fields["time"]), float(fields["value"])
        if not math.isfinite(flow):
            continue
        if day in values and values[day] != flow:
            raise ValueError(f"Conflicting approved daily discharge values for USGS-{site_id} on {day}")
        values[day] = flow
    return values


def _read_source(url: str) -> dict:
    request = Request(url, headers={"User-Agent": "halo-streamflow-charts/1.0", "Accept": "application/geo+json"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=45) as response:
                return json.load(response)
        except (URLError, TimeoutError) as error:
            if attempt == 2 or (isinstance(error, HTTPError) and error.code not in (429, 500, 502, 503, 504)):
                raise
            sleep(2**attempt)


def _download(site: Site, split: Split) -> dict[date, float]:
    url = _source_url(site.id, split.start, split.end)
    features = []
    visited = set()
    while url:
        if url in visited:
            raise ValueError(f"USGS pagination repeated for {site.id}")
        visited.add(url)
        payload = _read_source(url)
        features.extend(payload["features"])
        url = next((link["href"] for link in payload["links"] if link["rel"] == "next"), None)
    values = parse_daily_values(site.id, features)
    if not values or min(values) < split.start or max(values) > split.end:
        raise ValueError(f"USGS site {site.id} returned an empty or out-of-range date window")
    logger.info("USGS %s approved observations: %d", site.id, len(values))
    return values


def answer_for_task(
    task: str,
    dates: list[date],
    values: list[float | None],
    *,
    threshold: float | None = None,
    query_date: date | None = None,
) -> Answer:
    """Derive the answer only from the marks that the figure shows."""
    abstain = {"status": "abstain", "answer": None, "evidence_dates": []}
    observations = dict(zip(dates, values, strict=True))
    if task == "peak_date":
        peak = max((value for value in values if value is not None), default=None)
        peaks = [day.isoformat() for day, value in observations.items() if value is not None and value == peak]
        if len(peaks) != 1:
            return abstain
        return {"status": "answered", "answer": {"peak_date": peaks[0]}, "evidence_dates": peaks}
    if threshold is None or task not in ("above_threshold", "longest_interval"):
        raise ValueError(f"Unsupported task {task} or missing threshold")
    if task == "above_threshold":
        value = observations.get(query_date) if query_date is not None else None
        if query_date is None or value is None:
            return abstain
        return {
            "status": "answered",
            "answer": {"above": value > threshold},
            "evidence_dates": [query_date.isoformat()],
        }
    above = [day for day, value in observations.items() if value is not None and value > threshold]
    groups = groupby(enumerate(above), key=lambda item: item[1].toordinal() - item[0])
    runs = [[day for _, day in run] for _, run in groups]
    if not runs:
        return abstain
    longest = max(map(len, runs))
    winners = [run for run in runs if len(run) == longest]
    if len(winners) != 1:
        return abstain
    start, end = winners[0][0].isoformat(), winners[0][-1].isoformat()
    return {
        "status": "answered",
        "answer": {"start_date": start, "end_date": end, "duration_days": longest},
        "evidence_dates": [start] if start == end else [start, end],
    }


def _visible_case(task: str, kind: str, dates: list[date], values: list[float | None], generator: random.Random):
    plotted = [value for value in values if value is not None]
    if len(plotted) < WINDOW_DAYS - 2:
        return None
    spread = max(plotted) - min(plotted)
    if not spread:
        return None
    if task == "peak_date":
        high, runner_up = sorted(plotted, reverse=True)[:2]
        if 0 < high - runner_up < 0.10 * spread:
            return None
        return values, None, None, answer_for_task(task, dates, values)

    levels = sorted(set(plotted))
    thresholds = []
    for low, high in pairwise(levels):
        midpoint = round((low + high) / 2, 2)
        if min(midpoint - low, high - midpoint) >= 0.075 * spread:
            thresholds.append(midpoint)
    if not thresholds:
        return None
    generator.shuffle(thresholds)
    if task == "above_threshold":
        threshold = thresholds[0]
        if kind == "missing":
            index = generator.choice([index for index, value in enumerate(values) if value is not None])
            values = list(values)
            values[index] = None
        else:
            want_above = kind == "above"
            index = generator.choice(
                [
                    index
                    for index, value in enumerate(values)
                    if value is not None and (value > threshold) == want_above
                ]
            )
        query_date = dates[index]
        return (
            values,
            threshold,
            query_date,
            answer_for_task(task, dates, values, threshold=threshold, query_date=query_date),
        )

    for threshold in thresholds:
        answer = answer_for_task(task, dates, values, threshold=threshold)
        interval = answer["answer"]
        interval_kind = "tie" if interval is None else "single" if interval["duration_days"] == 1 else "multi"
        if interval_kind == kind:
            return values, threshold, None, answer
    return None


def _plot_limits(markers: list[float]) -> tuple[float, float, float]:
    low, high = min(markers), max(markers)
    step = (high - low) / 4
    unit = 10 ** math.floor(math.log10(step))
    tick = next(factor * unit for factor in (1, 2, 2.5, 5, 10) if factor * unit >= step)
    return (math.floor(low / tick) - 0.45) * tick, (math.ceil(high / tick) + 0.45) * tick, tick


def _format_flow(value: float) -> str:
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def _render(split: Split, site: Site, dates: list[date], values: list[float | None], threshold: float | None) -> bytes:
    background, paper, ink, grid, series, reference = PALETTES[split.style]
    image = Image.new("RGB", (864, 470), background)
    draw = ImageDraw.Draw(image)
    small = ImageFont.load_default(size=16)
    regular = ImageFont.load_default(size=19)
    title = ImageFont.load_default(size=27)
    draw.text((20, 17), site.name, font=title, fill=ink)
    draw.text(
        (21, 55), f"USGS-{site.id}  |  Daily mean discharge  |  {dates[0]} to {dates[-1]}", font=regular, fill=ink
    )
    draw.text((21, 85), "Discharge (ft^3/s)", font=small, fill=ink)
    if threshold is not None:
        draw.text((362, 85), f"Dashed line: {_format_flow(threshold)} ft^3/s", font=small, fill=reference)

    x0, y0, x1, y1 = 96, 112, 838, 393
    shown = [value for value in values if value is not None]
    if threshold is not None:
        shown.append(threshold)
    lower, upper, tick = _plot_limits(shown)

    def y(value: float) -> float:
        return y1 - (value - lower) / (upper - lower) * (y1 - y0)

    draw.rectangle((x0, y0, x1, y1), fill=paper, outline=grid)
    for index in range(math.ceil(lower / tick), math.floor(upper / tick) + 1):
        value = index * tick
        position = y(value)
        draw.line((x0, position, x1, position), fill=grid)
        draw.text((x0 - 8, position), _format_flow(value), font=small, fill=ink, anchor="rm")
    if threshold is not None:
        for start in range(x0, x1, 15):
            draw.line((start, y(threshold), min(start + 9, x1), y(threshold)), fill=reference, width=2)

    previous = None
    for index, (day, value) in enumerate(zip(dates, values, strict=True)):
        x = x0 + (index + 0.5) * (x1 - x0) / len(dates)
        draw.line((x, y1, x, y1 + 5), fill=ink)
        draw.text((x, y1 + 11), day.strftime("%m-%d"), font=small, fill=ink, anchor="mt")
        if value is None:
            previous = None
            continue
        py = y(value)
        if split.style == "line" and previous is not None:
            draw.line((previous, (x, py)), fill=series, width=3)
        if split.style == "stems":
            draw.line((x, y1, x, py), fill=series, width=2)
        if split.style == "diamonds":
            draw.polygon([(x, py - 7), (x + 7, py), (x, py + 7), (x - 7, py)], fill=series)
        else:
            draw.ellipse((x - 5, py - 5, x + 5, py + 5), fill=series)
        previous = (x, py)
    draw.text((x0, 440), "Dates are month-day. A day without a marker has no visible value.", font=small, fill=ink)
    with io.BytesIO() as output:
        image.save(output, format="PNG")
        return output.getvalue()


def build_chart_row(
    split: Split, site: Site, row_id: str, dates: list[date], values: list[float | None], task: str, case
) -> dict:
    """Render one chart and attach its question, answer and source provenance."""
    visible, threshold, query_date, answer = case
    prompt = PROMPTS[split.prompt_family][task].format(query_date=query_date)
    answer_example, dates_description = EVIDENCE[task]
    prompt += (
        ' Use visible marks only. Reply with one JSON object with keys "status", "answer", and "evidence_dates".'
        f' For a definite result use status "answered", answer of the form {answer_example}, and evidence_dates containing '
        f"{dates_description} in YYYY-MM-DD format. If the chart cannot establish a unique answer, reply "
        '{"status":"abstain","answer":null,"evidence_dates":[]}.'
    )
    target = json.dumps(answer, separators=(",", ":"))
    png = _render(split, site, dates, visible, threshold)
    source_values = json.dumps(dict(zip(map(date.isoformat, dates), values, strict=True)), separators=(",", ":"))
    return {
        "id": row_id,
        "image": {"bytes": png, "path": None},
        "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": target}],
        "task": task,
        "target_json": target,
        "split": split.name,
        "site_id": f"USGS-{site.id}",
        "site_name": site.name,
        "watershed_huc": site.watershed,
        "window_start": dates[0].isoformat(),
        "window_end": dates[-1].isoformat(),
        "render_style": split.style,
        "prompt_family": split.prompt_family,
        "source_url": _source_url(site.id, dates[0], dates[-1]),
        "source_values_json": source_values,
        "source_values_sha256": hashlib.sha256(source_values.encode()).hexdigest(),
        "threshold_cfs": threshold,
        "query_date": query_date.isoformat() if query_date is not None else None,
        "hidden_dates": [
            day.isoformat() for day, raw, shown in zip(dates, values, visible, strict=True) if raw != shown
        ],
        "image_sha256": hashlib.sha256(png).hexdigest(),
    }


def build_dataset(
    split: Split, observations: dict[str, dict[date, float]], *, limit: int | None = None
) -> datasets.Dataset:
    """Select one reproducible task per nonoverlapping station window and embed its PNG."""
    size = split.limit if limit is None else limit
    if size <= 0:
        raise ValueError("The dataset limit must be positive")
    candidates = []
    for site in split.sites:
        if site.id not in observations:
            continue
        for offset in range(0, (split.end - split.start).days + 2 - WINDOW_DAYS, WINDOW_DAYS):
            start = split.start + timedelta(days=offset)
            row_id = f"streamflow-v2-{site.id}-{start}"
            candidates.append((hashlib.sha256(row_id.encode()).digest(), site, start, row_id))

    rows = []
    remaining = CASE_QUOTAS.copy()
    for digest, site, start, row_id in sorted(candidates):
        dates = [start + index * DAY for index in range(WINDOW_DAYS)]
        values = [observations[site.id].get(day) for day in dates]
        # Case assignment uses observations as well as identity, so ranks and IDs do not encode the target.
        generator = random.Random(digest + json.dumps(values).encode())
        profiles = list(remaining)
        generator.shuffle(profiles)
        for task, kind in profiles:
            case = _visible_case(task, kind, dates, values, generator)
            if case is None:
                continue
            rows.append(build_chart_row(split, site, row_id, dates, values, task, case))
            remaining[task, kind] -= 1
            if not remaining[task, kind]:
                del remaining[task, kind]
            if not remaining:
                remaining = CASE_QUOTAS.copy()
            break
        if len(rows) == size:
            break
    if len(rows) < size:
        raise ValueError(f"{split.name} yielded {len(rows)} eligible charts against requested {size}")
    rows.sort(key=lambda row: hashlib.sha256(f"presentation/{row['id']}".encode()).digest())
    return datasets.Dataset.from_list(rows, features=FEATURES)


def _summary(rows: datasets.Dataset) -> dict:
    counts = Counter()
    for row in rows.select_columns(["task", "target_json", "window_start"]):
        task = row["task"]
        target = json.loads(row["target_json"])
        answer = target["answer"]
        if answer is None:
            label = "abstain"
        elif task == "above_threshold":
            label = str(answer["above"]).lower()
        elif task == "longest_interval":
            label = f"{answer['duration_days']} days"
        else:
            offset = date.fromisoformat(answer["peak_date"]) - date.fromisoformat(row["window_start"])
            label = f"day {offset.days + 1}"
        counts[f"{task}/{label}"] += 1
    return dict(sorted(counts.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    split = SPLITS[args.split]
    rows = build_dataset(split, {site.id: _download(site, split) for site in split.sites}, limit=args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(args.output)
    logger.info("%s", json.dumps({"split": args.split, "rows": len(rows), "target_counts": _summary(rows)}))


if __name__ == "__main__":
    main()
