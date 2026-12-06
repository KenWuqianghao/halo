"""Prepare literal intent and slot targets from the official MASSIVE 1.1 archive."""

import argparse
import hashlib
import io
import json
import logging
import re
import tarfile
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import NamedTuple
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)

ARCHIVE_URL = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
ARCHIVE_SHA256 = "4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577"
SOURCE_MEMBER = "1.1/data/en-US.jsonl"
SOURCE_COUNTS = {"train": 2538, "dev": 463, "test": 672}
SCENARIOS = frozenset(("audio", "lists", "music", "play"))
INTENTS = {
    "audio_volume_down": "lower volume",
    "audio_volume_mute": "mute, unmute, or pause audio",
    "audio_volume_other": "set volume to a level or otherwise adjust it without a direction",
    "audio_volume_up": "raise volume",
    "lists_createoradd": "create a list or add an item, including editing a playlist",
    "lists_query": "ask for a list or about its contents",
    "lists_remove": "delete a list or remove an item",
    "music_dislikeness": "express dislike or request skipping or avoiding a song",
    "music_likeness": "express liking or preference for music",
    "music_query": "ask about music or a song, title, or artist",
    "music_settings": "change a music playback setting such as shuffle or repeat",
    "play_audiobook": "start, continue, or navigate an audiobook",
    "play_game": "play a game",
    "play_music": "play music or a playlist",
    "play_podcasts": "play a podcast",
    "play_radio": "play a radio station",
}
# The slot roster is drawn from the official training and development annotations.
SLOTS = frozenset(
    [
        "app_name",
        "artist_name",
        "audiobook_author",
        "audiobook_name",
        "business_name",
        "change_amount",
        "date",
        "device_type",
        "drink_type",
        "event_name",
        "game_name",
        "game_type",
        "general_frequency",
        "house_place",
        "list_name",
        "meal_type",
        "media_type",
        "movie_name",
        "music_album",
        "music_descriptor",
        "music_genre",
        "person",
        "place_name",
        "player_setting",
        "playlist_name",
        "podcast_descriptor",
        "podcast_name",
        "radio_name",
        "relation",
        "song_name",
        "time",
        "timeofday",
        "transport_type",
    ]
)
PROMPT_EXAMPLES = (
    ("this is louder than i wanted please lower the volume", {"intent": "audio_volume_down", "slots": []}),
    (
        "start the audiobook tin lanterns by mira penn",
        {
            "intent": "play_audiobook",
            "slots": [
                {"name": "audiobook_name", "value": "tin lanterns"},
                {"name": "audiobook_author", "value": "mira penn"},
            ],
        },
    ),
)
SYSTEM_PROMPT = (
    "Classify the voice-assistant utterance with exactly one of these intent labels:\n"
    + "\n".join(f"- {intent}: {description}" for intent, description in INTENTS.items())
    + "\n\nExtract task arguments using these slot names: "
    + ", ".join(sorted(SLOTS))
    + ". A `change_amount` is a requested amount or level, a `player_setting` is a playback mode or command, "
    "and `song_name`, `artist_name`, `music_album`, and `playlist_name` are distinct names. "
    "Copy every slot value exactly from the utterance, including its original spelling and case. Keep repeated "
    "mentions, use utterance order, and leave slots empty when none are present.\n"
    'Return only one JSON object with the exact form {"intent":"INTENT_LABEL","slots":[{"name":"SLOT_NAME",'
    '"value":"EXACT_TEXT"}]}. Do not include markdown or explanations.\n\nExamples:\n'
    + "\n".join(
        f"Utterance: {utterance}\nJSON: {json.dumps(answer, ensure_ascii=False, separators=(',', ':'))}"
        for utterance, answer in PROMPT_EXAMPLES
    )
)
SLOT_ANNOTATION = re.compile(r"\[([a-z_]+) : ([^\[\]]+)\]")
WORD = re.compile(r"\w+(?:['’]\w+)*")
DEV_SCREEN_SIZE = 128
DEV_SCREEN_SEED = "massive-en-us-dev-screen-v1"
MIN_NEAR_WORDS = 6


class Parsed(NamedTuple):
    slots: list[dict[str, str]]
    template: str


class Case(NamedTuple):
    source: dict
    parsed: Parsed
    normal: str
    words: tuple[str, ...]
    delex: tuple[str, ...] | None


def _parse_annotation(utterance: str, annotated: str) -> Parsed:
    raw, delex, slots = [], [], []
    end = 0
    for match in SLOT_ANNOTATION.finditer(annotated):
        previous = annotated[end : match.start()]
        name, value = match.groups()
        if name not in SLOTS:
            raise ValueError(f"Unknown MASSIVE slot name {name!r}")
        if not value.strip():
            raise ValueError("Empty MASSIVE slot annotation")
        raw.extend((previous, value))
        delex.extend((previous, " <slot> "))
        slots.append({"name": name, "value": value})
        end = match.end()
    raw.append(annotated[end:])
    delex.append(annotated[end:])
    template = "".join(delex)
    if "[" in template or "]" in template:
        raise ValueError("Malformed MASSIVE slot annotation")
    if "".join(raw) != utterance:
        raise ValueError("MASSIVE slot annotation does not reconstruct the utterance exactly")
    return Parsed(slots, template)


def parse_slots(utterance: str, annotated: str) -> list[dict[str, str]]:
    """Return literal annotated spans in utterance order, including repeated mentions."""
    return _parse_annotation(utterance, annotated).slots


def _record(case: Case, *, training: bool) -> dict:
    raw = case.source
    intent = raw["intent"]
    answer = {"intent": intent, "slots": case.parsed.slots}
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": raw["utt"]}]
    if training:
        messages.append(
            {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False, separators=(",", ":"))}
        )
        return {"id": raw["id"], "messages": messages}
    return {"id": raw["id"], "messages": messages, "answer": answer, "scenario": raw["scenario"], "intent": intent}


def _normalized(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _case(raw: dict) -> Case:
    intent = raw["intent"]
    if intent not in INTENTS or intent.split("_", maxsplit=1)[0] != raw["scenario"]:
        raise ValueError(f"Unexpected MASSIVE intent and scenario for ID {raw['id']}")
    normal = _normalized(raw["utt"])
    if not normal:
        raise ValueError(f"Empty MASSIVE utterance for ID {raw['id']}")
    parsed = _parse_annotation(raw["utt"], raw["annot_utt"])
    skeleton = tuple(re.findall(r"<slot>|\w+(?:['’]\w+)*", _normalized(parsed.template)))
    delex = skeleton if parsed.slots and sum(word != "<slot>" for word in skeleton) >= 2 else None
    return Case(raw, parsed, normal, tuple(WORD.findall(normal)), delex)


def build_record(raw: dict, *, training: bool) -> dict:
    """Build the same raw user prompt for both model arms, with labels carried separately."""
    return _record(_case(raw), training=training)


def _deletions(words: tuple[str, ...]):
    for index in range(len(words)):
        yield words[:index] + words[index + 1 :]


class SplitIndex:
    """Index raw text, delexicalized templates, and lexical deletion signatures."""

    def __init__(self, cases: list[Case]):
        self.normal = {case.normal: case for case in cases}
        self.delex = {case.delex: case for case in cases if case.delex is not None}
        self.lexical = {case.words: case for case in cases if len(case.words) >= MIN_NEAR_WORDS}
        self.deleted = {signature: case for words, case in self.lexical.items() for signature in _deletions(words)}

    def match(self, case: Case) -> tuple[str, Case] | None:
        """Return the first held-out collision, prioritizing exact raw text over lexical similarity."""
        if matched := self.normal.get(case.normal):
            return "exact", matched
        if matched := self.delex.get(case.delex):
            return "delex", matched
        if len(case.words) < MIN_NEAR_WORDS:
            return None
        if matched := self.lexical.get(case.words) or self.deleted.get(case.words):
            return "near", matched
        for signature in _deletions(case.words):
            if matched := self.lexical.get(signature) or self.deleted.get(signature):
                return "near", matched
        return None


def _partition_overlaps(splits: dict[str, list[Case]]) -> dict:
    audit = {}
    for left, right in combinations(splits, 2):
        index = SplitIndex(splits[right])
        hits = Counter()
        for case in splits[left]:
            if matched := index.match(case):
                hits[matched[0]] += 1
        audit[f"{left}/{right}"] = {name: hits[name] for name in ("exact", "delex", "near")}
    return audit


def _split_stats(cases: list[Case]) -> dict:
    return {
        "rows": len(cases),
        "intents": dict(Counter(case.source["intent"] for case in cases)),
        "scenarios": dict(Counter(case.source["scenario"] for case in cases)),
        "with_slots": sum(bool(case.parsed.slots) for case in cases),
        "within_split_raw_duplicate_rows": len(cases) - len({case.normal for case in cases}),
    }


def prepare_splits(rows: list[dict]) -> tuple[dict[str, list[dict]], dict]:
    """Keep the complete official test and filter lower-priority splits for overlap."""
    official = {split: [] for split in SOURCE_COUNTS}
    seen = set()
    for raw in rows:
        if raw["locale"] != "en-US" or raw["scenario"] not in SCENARIOS:
            continue
        case_id, partition = raw["id"], raw["partition"]
        if not isinstance(case_id, str) or not case_id or case_id in seen or partition not in official:
            raise ValueError(f"Invalid ID or partition in MASSIVE source: {case_id!r}, {partition!r}")
        seen.add(case_id)
        try:
            official[partition].append(_case(raw))
        except ValueError as error:
            raise ValueError(f"MASSIVE case {case_id!r}: {error}") from error

    excluded = {"exact": [], "delex": [], "near": []}
    all_source_index = SplitIndex([case for cases in official.values() for case in cases])
    for utterance, answer in PROMPT_EXAMPLES:
        prompt_case = Case(
            {}, Parsed(answer["slots"], utterance), _normalized(utterance), tuple(WORD.findall(utterance)), None
        )
        if collision := all_source_index.match(prompt_case):
            raise ValueError(
                f"MASSIVE prompt example overlaps ({collision[0]}) with source ID {collision[1].source['id']}"
            )
    curated = {"test": official["test"]}
    test_index = SplitIndex(curated["test"])
    for split in ("dev", "train"):
        held_out = [test_index] if split == "dev" else [test_index, SplitIndex(curated["dev"])]
        retained = []
        for case in official[split]:
            hit = next((match for index in held_out if (match := index.match(case)) is not None), None)
            if hit is None:
                retained.append(case)
                continue
            reason, matched = hit
            excluded[reason].append(
                {
                    "id": case.source["id"],
                    "split": split,
                    "intent": case.source["intent"],
                    "matched_id": matched.source["id"],
                }
            )
        curated[split] = retained

    overlaps = _partition_overlaps({name: curated[name] for name in SOURCE_COUNTS})
    if any(any(counts.values()) for counts in overlaps.values()):
        raise ValueError(f"Unexpected MASSIVE output split overlap: {overlaps}")
    records = {name: [_record(case, training=name == "train") for case in curated[name]] for name in SOURCE_COUNTS}
    audit = {
        "source_splits": {name: _split_stats(cases) for name, cases in official.items()},
        "source_overlap": _partition_overlaps(official),
        "output_overlap": overlaps,
        "output_splits": {name: _split_stats(cases) for name, cases in curated.items()},
        "excluded_exact": excluded["exact"],
        "excluded_delex": excluded["delex"],
        "excluded_near": excluded["near"],
        "delex_exempt_short": {
            name: sum(bool(case.parsed.slots) and case.delex is None for case in cases)
            for name, cases in official.items()
        },
        "deduplication": {
            "priority": ["test", "dev", "train"],
            "exact": "Unicode NFKC, casefold and collapse whitespace",
            "delex": "Replace each slot with <slot> and tokenize skeleton, requiring at least two non-slot words",
            "near": (
                f"At least {MIN_NEAR_WORDS} lexical tokens in each row. Token sequences match as-is, after deleting one "
                "token from either row, or after deleting one token from each row at any position."
            ),
            "within_split_rows_preserved": True,
            "official_test_preserved": True,
        },
    }
    return records, audit


def _screen_order(row: dict) -> bytes:
    return hashlib.sha256(f"{DEV_SCREEN_SEED}/{row['id']}".encode()).digest()


def select_dev_screen(rows: list[dict], *, size: int = DEV_SCREEN_SIZE) -> list[dict]:
    """Allocate one case per available intent, then apportion remaining cases by prevalence."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["intent"]].append(row)
    if not groups or not len(groups) <= size <= len(rows):
        raise ValueError("Dev screen must include at least one case per available intent and fit the dev split")
    remaining, capacity = size - len(groups), len(rows) - len(groups)
    quotas = dict.fromkeys(groups, 1)
    fractions = {}
    if remaining:
        for intent, cases in groups.items():
            extra, fractions[intent] = divmod(remaining * (len(cases) - 1), capacity)
            quotas[intent] += extra
        unassigned = size - sum(quotas.values())
        for intent in sorted(fractions, key=lambda label: (-fractions[label], label))[:unassigned]:
            quotas[intent] += 1
    selected = [row for intent, cases in groups.items() for row in sorted(cases, key=_screen_order)[: quotas[intent]]]
    return sorted(selected, key=_screen_order)


def _download() -> tuple[list[dict], str]:
    request = Request(ARCHIVE_URL, headers={"User-Agent": "halo-massive-intent/1.0"})
    with urlopen(request, timeout=60) as response:
        archive = response.read()
    actual = hashlib.sha256(archive).hexdigest()
    if actual != ARCHIVE_SHA256:
        raise ValueError(f"MASSIVE archive SHA-256 differs from pinned digest: {actual}")
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        member = tar.extractfile(SOURCE_MEMBER)
        if member is None:
            raise ValueError(f"MASSIVE archive does not contain {SOURCE_MEMBER}")
        source = member.read()
    return [json.loads(line) for line in source.splitlines()], hashlib.sha256(source).hexdigest()


def _write_rows(path: Path, rows: list[dict]) -> str:
    data = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    source, source_digest = _download()
    outputs, summary = prepare_splits(source)
    counts = {name: stats["rows"] for name, stats in summary["source_splits"].items()}
    if counts != SOURCE_COUNTS or len(outputs["test"]) != SOURCE_COUNTS["test"]:
        raise ValueError(f"Expected all official MASSIVE source rows and test preservation, found {counts}")
    outputs["dev_screen"] = select_dev_screen(outputs["dev"])
    summary["source"] = {
        "url": ARCHIVE_URL,
        "archive_sha256": ARCHIVE_SHA256,
        "member": SOURCE_MEMBER,
        "member_sha256": source_digest,
        "license": "CC BY 4.0",
        "scenarios": sorted(SCENARIOS),
    }
    summary["dev_screen"] = {
        "seed": DEV_SCREEN_SEED,
        "rows": len(outputs["dev_screen"]),
        "intents": dict(Counter(row["intent"] for row in outputs["dev_screen"])),
    }
    summary["system_prompt_sha256"] = hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()
    summary["prompt_example_check"] = (
        "Both static examples are distinct from all source rows by exact and lexical checks"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary["sha256"] = {}
    for split, rows in outputs.items():
        filename = f"{split}.jsonl"
        summary["sha256"][filename] = _write_rows(args.output_dir / filename, rows)
        logger.info("Wrote %d rows for %s", len(rows), split)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
