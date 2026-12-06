"""Prepare fixed Re-DocRED document splits for directed relation extraction."""

import argparse
import gzip
import hashlib
import json
import logging
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import NamedTuple
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)

SOURCE_REPOSITORY = "tonytan48/Re-DocRED"
SOURCE_REVISION = "ccfb54f5ddf5836027c87badda10f6dfc56efaac"
SOURCE_COUNTS = {"train": 3053, "dev": 500, "test": 500}
SOURCE_SHA256 = {
    "train": "c40a137a1c57f3e2daaf5ebf511eaa1518f9305ffaa3052d46271921a91826f2",
    "dev": "051ee1d057204a5d08ef5502beacdadf191245b5eaf0e29ec2c607cf002c016f",
    "test": "ea673b7ef91e16510d7eb88863d3903e47318dc5653ef361266f27ae3b84723c",
}
ONTOLOGY_URL = "https://huggingface.co/datasets/thunlp/docred/resolve/7985b4e0371e6c61a756feb41b7b27becf71c666/data/rel_info.json.gz"
ONTOLOGY_SHA256 = "7ef27efff537ba89ae66f6f4e60e4908d4df3860a4c2819ea94fa5ed696bdc70"
DEV_SCREEN_SEED = "redocred-official-dev-v1"
DEV_SCREEN_SIZE = 100
RELATION_COUNT = 16
SHINGLE_SIZE = 5
MIN_NEAR_TOKENS = 20
NEAR_PERCENT = 85
PROPERTY = re.compile(r"P[1-9][0-9]*")
WORD = re.compile(r"\w+")
SYSTEM_INSTRUCTIONS = (
    "Read the supplied document and extract every supported directed relation between the listed entity IDs. "
    "Use only the property IDs below and only claims supported by the document. An entity can have several mentions, "
    "and evidence may span sentences. Return only a JSON array of [source_entity_id, property_id, "
    "destination_entity_id] triples. Entity indices are zero-based integers. Include each supported triple once and "
    "return [] when none are supported.\n\nRelations (source to destination):\n"
)

Triple = tuple[int, str, int]


class Mention(NamedTuple):
    name: str
    sentence: int


class Document(NamedTuple):
    title: str
    sentences: tuple[str, ...]
    entities: tuple[tuple[Mention, ...], ...]
    gold: tuple[Triple, ...]
    cross_sentence: tuple[Triple, ...]


class Fingerprint(NamedTuple):
    title: str
    exact_text: str
    shingles: frozenset[tuple[str, ...]]


def _require_index(value: object, size: int, name: str) -> int:
    if type(value) is not int or not 0 <= value < size:
        raise ValueError(f"Invalid {name}: {value!r} outside [0, {size})")
    return value


def parse_document(raw: dict) -> Document:
    """Read official mention indices and separate relations with no co-sentential mention pair."""
    title = raw["title"]
    sentences = raw["sents"]
    if not isinstance(title, str) or not title.strip() or not sentences:
        raise ValueError("Re-DocRED document requires a title and sentences")
    entities = []
    for cluster in raw["vertexSet"]:
        mentions = []
        for annotation in cluster:
            sentence = _require_index(annotation["sent_id"], len(sentences), "mention sentence index")
            start, end = annotation["pos"]
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(sentences[sentence]):
                raise ValueError(f"Invalid mention span: {annotation['pos']!r} in sentence {sentence}")
            name = " ".join(sentences[sentence][start:end])
            mentions.append(Mention(name, sentence))
        if not mentions:
            raise ValueError(f"Empty entity mention cluster in Re-DocRED document {title!r}")
        entities.append(tuple(mentions))
    sentence_sets = [{mention.sentence for mention in mentions} for mentions in entities]

    all_triples, cross_sentence = set(), set()
    for label in raw["labels"]:
        head = _require_index(label["h"], len(entities), "head entity index")
        tail = _require_index(label["t"], len(entities), "tail entity index")
        relation = label["r"]
        if head == tail or not isinstance(relation, str) or PROPERTY.fullmatch(relation) is None:
            raise ValueError(f"Invalid directed relation {head}, {relation!r}, {tail}")
        for sentence in label["evidence"]:
            _require_index(sentence, len(sentences), "evidence index")
        triple = (head, relation, tail)
        if triple in all_triples:
            raise ValueError(f"Duplicate relation {triple!r} in Re-DocRED document {title!r}")
        all_triples.add(triple)
        if sentence_sets[head].isdisjoint(sentence_sets[tail]):
            cross_sentence.add(triple)
    return Document(
        title,
        tuple(" ".join(sentence) for sentence in sentences),
        tuple(entities),
        tuple(sorted(all_triples)),
        tuple(sorted(cross_sentence)),
    )


def _utterance(document: Document) -> str:
    lines = [
        "Document:",
        *(f"{index}: {text}" for index, text in enumerate(document.sentences)),
        "",
        "Entity mentions (by sentence):",
    ]
    for index, mentions in enumerate(document.entities):
        groups = defaultdict(set)
        for name, sentence in mentions:
            groups[name].add(sentence)
        aliases = "; ".join(f"{name} [{','.join(map(str, sorted(seen)))}]" for name, seen in groups.items())
        lines.append(f"{index}: {aliases}")
    return "\n".join(lines)


def build_record(document: Document, ontology: dict[str, str], *, training: bool) -> dict:
    """Use the same document and relation ontology for training and matched evaluation prompts."""
    system = SYSTEM_INSTRUCTIONS + "\n".join(f"{key}: {label}" for key, label in ontology.items())
    messages = [{"role": "system", "content": system}, {"role": "user", "content": _utterance(document)}]
    gold = [list(triple) for triple in document.gold if triple[1] in ontology]
    if training:
        messages.append({"role": "assistant", "content": json.dumps(gold, separators=(",", ":"))})
        return {"messages": messages, "reasoning_effort": "low"}
    return {
        "id": document.title,
        "messages": messages,
        "gold": gold,
        "cross_sentence_gold": [list(triple) for triple in document.cross_sentence if triple[1] in ontology],
        "entity_count": len(document.entities),
        "relation_ids": list(ontology),
    }


def _normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _fingerprint(document: Document) -> Fingerprint:
    text = _normalized(" ".join(document.sentences))
    tokens = WORD.findall(text)
    shingles = (
        frozenset(zip(*(tokens[index:] for index in range(SHINGLE_SIZE)), strict=False))
        if len(tokens) >= MIN_NEAR_TOKENS
        else frozenset()
    )
    return Fingerprint(_normalized(document.title), hashlib.sha256(text.encode()).hexdigest(), shingles)


class OverlapIndex:
    """Index held-out titles, normalized text and word shingles for document deduplication."""

    def __init__(self, rows: list[tuple[Document, Fingerprint]]):
        self.titles = {fingerprint.title: doc.title for doc, fingerprint in rows}
        self.texts = {fingerprint.exact_text: doc.title for doc, fingerprint in rows}
        self.shingles = {doc.title: fingerprint.shingles for doc, fingerprint in rows}
        self.postings = defaultdict(list)
        for doc, fingerprint in rows:
            for shingle in fingerprint.shingles:
                self.postings[shingle].append(doc.title)

    def match(self, fingerprint: Fingerprint) -> tuple[str, str] | None:
        if match := self.titles.get(fingerprint.title):
            return "title", match
        if match := self.texts.get(fingerprint.exact_text):
            return "exact_text", match
        shared = Counter(title for shingle in fingerprint.shingles for title in self.postings.get(shingle, ()))
        near = []
        for title, joint in shared.items():
            union = len(fingerprint.shingles) + len(self.shingles[title]) - joint
            if 100 * joint >= NEAR_PERCENT * union:
                near.append((joint / union, title))
        return ("near_text", max(near)[1]) if near else None


def _audit(splits: dict[str, list[tuple[Document, Fingerprint]]]) -> dict:
    output = {}
    for left, right in combinations(splits, 2):
        index = OverlapIndex(splits[right])
        counts = Counter(
            match[0] for _, fingerprint in splits[left] if (match := index.match(fingerprint)) is not None
        )
        output[f"{left}/{right}"] = {reason: counts[reason] for reason in ("title", "exact_text", "near_text")}
    return output


def prepare_splits(
    sources: dict[str, list[dict]], ontology: dict[str, str], *, relation_count: int = RELATION_COUNT
) -> tuple[dict[str, list[dict]], dict]:
    """Keep official test and select a relation vocabulary after deduplicating lower splits."""
    if relation_count <= 0:
        raise ValueError("The relation count must be positive")
    official = {}
    for split in SOURCE_COUNTS:
        documents = [parse_document(raw) for raw in sources[split]]
        if len({document.title for document in documents}) != len(documents):
            raise ValueError(f"Duplicate Re-DocRED titles within the official {split} split")
        official[split] = [(document, _fingerprint(document)) for document in documents]

    curated = {"test": official["test"]}
    test_index = OverlapIndex(curated["test"])
    exclusions = []
    for split in ("dev", "train"):
        comparisons = [("test", test_index)]
        if split == "train":
            comparisons.append(("dev", OverlapIndex(curated["dev"])))
        retained = []
        for doc, fingerprint in official[split]:
            for held_out, index in comparisons:
                if match := index.match(fingerprint):
                    reason, matched_title = match
                    exclusions.append(
                        {
                            "split": split,
                            "title": doc.title,
                            "reason": reason,
                            "matched_split": held_out,
                            "matched_title": matched_title,
                        }
                    )
                    break
            else:
                retained.append((doc, fingerprint))
        curated[split] = retained

    curated = {split: curated[split] for split in SOURCE_COUNTS}
    output_overlaps = _audit(curated)
    if any(any(modes.values()) for modes in output_overlaps.values()):
        raise ValueError(f"Re-DocRED retained cross-split duplicates: {output_overlaps}")
    counts = Counter(triple[1] for doc, _ in curated["train"] for triple in doc.gold)
    selected = sorted(counts, key=lambda key: (-counts[key], key))[:relation_count]
    if len(selected) != relation_count or any(not ontology.get(key) for key in selected):
        raise ValueError(f"Re-DocRED training relations lack required DocRED names: {selected}")
    catalog = {key: ontology[key] for key in selected}
    outputs = {
        split: [build_record(doc, catalog, training=split == "train") for doc, _ in rows]
        for split, rows in curated.items()
    }
    summary = {
        "official_counts": {split: len(rows) for split, rows in official.items()},
        "retained_counts": {split: len(rows) for split, rows in curated.items()},
        "source_overlaps": _audit(official),
        "output_overlaps": output_overlaps,
        "exclusions": exclusions,
        "relation_ids": selected,
        "ontology": catalog,
        "train_relation_frequencies": dict(counts),
        "retained_source_titles": {split: [doc.title for doc, _ in rows] for split, rows in curated.items()},
        "deduplication": {
            "priority": ["test", "dev", "train"],
            "exact": "Unicode NFKC, casefold and collapsed whitespace for title or entire document text",
            "near": f"Jaccard >= {NEAR_PERCENT}% on {SHINGLE_SIZE}-word shingles, both documents at least {MIN_NEAR_TOKENS} words",
        },
        "cross_sentence": "No sentence contains an annotated mention of both relation endpoints",
    }
    return outputs, summary


def select_dev_screen(rows: list[dict], *, size: int = DEV_SCREEN_SIZE) -> list[dict]:
    """Select a fixed dev subset using only source IDs and the published screen seed."""
    if not 0 < size <= len(rows):
        raise ValueError("The development screen size must be positive and fit the development split")
    return sorted(rows, key=lambda row: hashlib.sha256(f"{DEV_SCREEN_SEED}/{row['id']}".encode()).digest())[:size]


def _fetch_verified(url: str, digest: str) -> bytes:
    request = Request(url, headers={"User-Agent": "halo-redocred-competition/1.0"})
    with urlopen(request, timeout=70) as response:
        data = response.read()
    actual = hashlib.sha256(data).hexdigest()
    if actual != digest:
        raise ValueError(f"Re-DocRED source {url} has unexpected SHA-256 {actual}")
    return data


def _write_rows(path: Path, rows: list[dict]) -> str:
    data = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    base = f"https://raw.githubusercontent.com/{SOURCE_REPOSITORY}/{SOURCE_REVISION}/data"
    urls = {split: f"{base}/{split}_revised.json" for split in SOURCE_COUNTS}
    sources = {split: json.loads(_fetch_verified(url, SOURCE_SHA256[split])) for split, url in urls.items()}
    if {name: len(rows) for name, rows in sources.items()} != SOURCE_COUNTS:
        raise ValueError("The pinned Re-DocRED files do not contain the expected official counts")
    ontology = json.loads(gzip.decompress(_fetch_verified(ONTOLOGY_URL, ONTOLOGY_SHA256)))
    outputs, summary = prepare_splits(sources, ontology)
    if len(outputs["test"]) != SOURCE_COUNTS["test"]:
        raise ValueError("The full official Re-DocRED test split is required")
    outputs["dev_screen"] = select_dev_screen(outputs["dev"])
    summary["dev_screen"] = {"seed": DEV_SCREEN_SEED, "rows": len(outputs["dev_screen"])}
    summary["source"] = {
        "repository": SOURCE_REPOSITORY,
        "revision": SOURCE_REVISION,
        "splits": {name: {"url": url, "sha256": SOURCE_SHA256[name]} for name, url in urls.items()},
        "ontology": {"url": ONTOLOGY_URL, "sha256": ONTOLOGY_SHA256},
        "attribution": [
            "Tan et al. (EMNLP 2022), Revisiting DocRED, https://arxiv.org/abs/2205.12696",
            f"Re-DocRED repository MIT license: https://github.com/{SOURCE_REPOSITORY}/blob/{SOURCE_REVISION}/LICENSE",
            "Source documents: Wikipedia contributors, https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use",
            "Source knowledge graph: Wikidata contributors, https://www.wikidata.org/wiki/Wikidata:Licensing",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary["sha256"] = {}
    for name, rows in outputs.items():
        filename = f"{name}.jsonl"
        summary["sha256"][filename] = _write_rows(args.output_dir / filename, rows)
        logger.info("Wrote %d rows for %s", len(rows), name)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
