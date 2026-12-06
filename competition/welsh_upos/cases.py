"""Build Welsh Universal Dependencies UPOS tagging cases."""

import argparse
import hashlib
import json
import re
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import pairwise
from pathlib import Path
from random import Random

SOURCE_REVISION = "219e8d4f2f562fc1fb85a9df4ea91b5ea75c7665"
SOURCE_ROOT = f"https://raw.githubusercontent.com/UniversalDependencies/UD_Welsh-CCG/{SOURCE_REVISION}"
SOURCE_SHA256 = (
    ("train", "9da8036f144dc6e74c5f52be4bade6d1b34494b649bc65935911b12fa21417c4"),
    ("dev", "268f8d60acf9224d8d0c611fb9ba3236f1f1a97242b4ba13eb029a2c912a5ec5"),
    ("test", "2a6cc2c9fffb01523436c91203fc5d656b2bf5a0b91868195527ee72a9a9f950"),
)
UPOS_TAGS = frozenset(
    [
        "ADJ",
        "ADP",
        "ADV",
        "AUX",
        "CCONJ",
        "DET",
        "INTJ",
        "NOUN",
        "NUM",
        "PART",
        "PRON",
        "PROPN",
        "PUNCT",
        "SCONJ",
        "SYM",
        "VERB",
        "X",
    ]
)
_NEAR_RATIO = 0.9
_NEAR_MIN_WORDS = 8
_TRAIN_LIMIT = 1024
_DEV_LIMIT = 128
_TEST_SENTENCES = 953
_SAMPLE_SEED = 42
_PROMPT = (
    "Assign a Universal Dependencies UPOS tag to each indexed Welsh token in context. "
    "The tag beside each token is a lookup suggestion. Correct it using sentence context. "
    "Return exactly one uppercase tag per index, in order, separated by spaces. "
    "Include punctuation and answer with tags only.\n"
    f"Allowed tags: {' '.join(sorted(UPOS_TAGS))}\n\n"
)

_CORRECTIONS_PROMPT = (
    "Check each suggested Universal Dependencies UPOS tag against the Welsh sentence. "
    "Return only changes, as INDEX=TAG pairs separated by spaces. For example, 3=VERB 8=ADP. "
    "Leave the other suggestions in place and return NONE when no tag needs to change. "
    f"Allowed tags: {' '.join(sorted(UPOS_TAGS))}\n\n"
)


@dataclass(frozen=True)
class Sentence:
    """Surface forms and aligned UPOS labels for one CoNLL-U sentence."""

    source_id: str
    tokens: tuple[str, ...]
    tags: tuple[str, ...]


def parse_conllu(source: str) -> list[Sentence]:
    """Read integer-ID rows in source order and reject missing sentence IDs or UPOS tags."""
    sentences = []
    seen_ids = set()
    for block in re.split(r"\n[ \t]*\n", source.replace("\r\n", "\n").strip()):
        if not block.strip():
            continue
        source_id = ""
        tokens = []
        tags = []
        for line in block.splitlines():
            if line.startswith("# sent_id = "):
                source_id = line.removeprefix("# sent_id = ").strip()
            if line.startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) != 10:
                raise ValueError(f"Expected ten CoNLL-U columns in sentence {source_id!r}.")
            identifier, token, _, tag, *_ = fields
            if re.fullmatch(r"[1-9][0-9]*-[1-9][0-9]*|[0-9]+\.[1-9][0-9]*", identifier):
                continue
            if identifier != str(len(tokens) + 1):
                raise ValueError(f"Unexpected token ID {identifier!r} in sentence {source_id!r}.")
            if not token or tag not in UPOS_TAGS:
                raise ValueError(f"Invalid token form or UPOS tag {tag!r} in sentence {source_id!r}.")
            tokens.append(token)
            tags.append(tag)
        if not source_id or source_id in seen_ids or not tokens:
            raise ValueError(f"Missing or duplicate sentence ID, or no tokens, in sentence {source_id!r}.")
        seen_ids.add(source_id)
        sentences.append(Sentence(source_id, tuple(tokens), tuple(tags)))
    if not sentences:
        raise ValueError("The CoNLL-U source contains no sentences.")
    return sentences


def _normalize(token: str) -> str:
    return unicodedata.normalize("NFKC", token).casefold()


def _sentence_key(sentence: Sentence) -> tuple[str, ...]:
    tokens = tuple(map(_normalize, sentence.tokens))
    words = tuple(token for token in tokens if any(not unicodedata.category(char).startswith("P") for char in token))
    return words or tokens


def _is_near_sentence(key: tuple[str, ...], reference: tuple[str, ...]) -> bool:
    if 2 * min(len(key), len(reference)) / (len(key) + len(reference)) < _NEAR_RATIO:
        return False
    match = SequenceMatcher(None, key, reference, autojunk=False)
    return match.quick_ratio() >= _NEAR_RATIO and match.ratio() >= _NEAR_RATIO


def _filter_overlaps(sentences: list[Sentence], references: list[Sentence]) -> tuple[list[Sentence], dict[str, int]]:
    reference_keys = {_sentence_key(sentence) for sentence in references}
    by_bigram = defaultdict(set)
    for key in reference_keys:
        if len(key) >= _NEAR_MIN_WORDS:
            for bigram in pairwise(key):
                by_bigram[bigram].add(key)
    kept = []
    counts = {"removed_exact": 0, "removed_near": 0}
    for sentence in sentences:
        key = _sentence_key(sentence)
        if key in reference_keys:
            counts["removed_exact"] += 1
            continue
        if len(key) >= _NEAR_MIN_WORDS:
            # A 90% ordered match on both long sequences must preserve a bigram.
            candidates = {reference for bigram in pairwise(key) for reference in by_bigram.get(bigram, ())}
            if any(_is_near_sentence(key, reference) for reference in candidates):
                counts["removed_near"] += 1
                continue
        kept.append(sentence)
    return kept, counts


def _most_common_tag(counts: Counter[str]) -> str:
    return min(counts, key=lambda tag: (-counts[tag], tag))


def _build_row(split: str, sentence: Sentence, lookup: dict[str, str], fallback: str, corrections: bool) -> dict:
    words = tuple(map(_normalize, sentence.tokens))
    suggestions = [lookup.get(word, fallback) for word in words]
    indexed = "\n".join(
        f"{index}. {json.dumps(token, ensure_ascii=False)} {tag}"
        for index, (token, tag) in enumerate(zip(sentence.tokens, suggestions, strict=True), 1)
    )
    prompt = _CORRECTIONS_PROMPT if corrections else _PROMPT
    messages = [{"role": "user", "content": prompt + indexed}]
    if split == "train":
        answer = " ".join(sentence.tags)
        if corrections:
            answer = (
                " ".join(
                    f"{index}={expected}"
                    for index, (proposed, expected) in enumerate(zip(suggestions, sentence.tags, strict=True), 1)
                    if proposed != expected
                )
                or "NONE"
            )
        messages.append({"role": "assistant", "content": answer})
    return {
        "id": f"{split}:{sentence.source_id}",
        "messages": messages,
        "answer_format": "corrections" if corrections else "sequence",
        "tokens": list(sentence.tokens),
        "tags": list(sentence.tags),
        "lookup": suggestions,
        "unseen": [word not in lookup for word in words],
    }


def _lookup_without_sentence(
    sentence: Sentence, token_counts: dict[str, Counter[str]], tag_counts: Counter[str]
) -> tuple[dict[str, str], str]:
    own = defaultdict(Counter)
    for token, tag in zip(sentence.tokens, sentence.tags, strict=True):
        own[_normalize(token)][tag] += 1
    lookup = {}
    for token, counts in own.items():
        other = token_counts[token] - counts
        if other:
            lookup[token] = _most_common_tag(other)
    remaining = tag_counts - Counter(sentence.tags)
    fallback = _most_common_tag(remaining) if remaining else "NOUN"
    return lookup, fallback


def build_cases(sources: dict[str, str], *, corrections: bool = False) -> tuple[dict[str, list[dict]], dict]:
    """Keep the official test, select disjoint lower-priority sets, and fit a training-only lookup."""
    official = {split: parse_conllu(sources[split]) for split in ("train", "dev", "test")}
    train, train_removed = _filter_overlaps(official["train"], official["test"] + official["dev"])
    dev, dev_removed = _filter_overlaps(official["dev"], official["test"])
    selected = {
        "train": Random(_SAMPLE_SEED).sample(train, min(_TRAIN_LIMIT, len(train))),
        "dev": Random(_SAMPLE_SEED).sample(dev, min(_DEV_LIMIT, len(dev))),
        "test": official["test"],
    }
    if not selected["train"] or not selected["dev"]:
        raise ValueError("No eligible training or development sentences remain after filtering.")
    token_counts = defaultdict(Counter)
    tag_counts = Counter()
    for sentence in selected["train"]:
        for token, tag in zip(sentence.tokens, sentence.tags, strict=True):
            token_counts[_normalize(token)][tag] += 1
            tag_counts[tag] += 1
    lookup = {token: _most_common_tag(counts) for token, counts in token_counts.items()}
    fallback = _most_common_tag(tag_counts)
    rows = {
        split: [_build_row(split, sentence, lookup, fallback, corrections) for sentence in selected[split]]
        for split in ("dev", "test")
    }
    rows["train"] = [
        _build_row("train", sentence, *_lookup_without_sentence(sentence, token_counts, tag_counts), corrections)
        for sentence in selected["train"]
    ]
    removed = {"train": train_removed, "dev": dev_removed, "test": {"removed_exact": 0, "removed_near": 0}}
    audit = {
        "source_revision": SOURCE_REVISION,
        "answer_format": "corrections" if corrections else "sequence",
        "source_license": "CC-BY-SA-4.0",
        "sample_seed": _SAMPLE_SEED,
        "near_min_words": _NEAR_MIN_WORDS,
        "near_ratio": _NEAR_RATIO,
        "lookup": {
            "fallback": fallback,
            "known_types": len(lookup),
            "normalization": "NFKC then casefold",
            "training_prompts": "exclude the current sentence",
            "evaluation_prompts": "use the full selected training split",
        },
        "splits": {
            split: {
                "official_sentences": len(official[split]),
                "sentences": len(cases),
                "tokens": sum(len(row["tokens"]) for row in cases),
                "unseen_tokens": sum(sum(row["unseen"]) for row in cases),
                "max_tokens": max(len(row["tokens"]) for row in cases),
                **removed[split],
            }
            for split, cases in rows.items()
        },
    }
    return rows, audit


def _load_sources(directory: Path | None) -> dict[str, str]:
    sources = {}
    for split, digest in SOURCE_SHA256:
        if directory is None:
            url = f"{SOURCE_ROOT}/cy_ccg-ud-{split}.conllu"
            with urllib.request.urlopen(url, timeout=30) as response:
                data = response.read()
        else:
            data = (directory / f"{split}.conllu").read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"The {split} CoNLL-U bytes do not match UD_Welsh-CCG at {SOURCE_REVISION}.")
        sources[split] = data.decode("utf-8")
    return sources


def main() -> None:
    """Write deterministic JSONL and an audit of the pinned source and output digests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sources", type=Path, help="Directory containing pinned train, dev, and test .conllu files.")
    parser.add_argument(
        "--corrections", action="store_true", help="Train and evaluate sparse changes to the lookup suggestions."
    )
    args = parser.parse_args()
    rows, audit = build_cases(_load_sources(args.sources), corrections=args.corrections)
    if len(rows["test"]) != _TEST_SENTENCES:
        raise ValueError(f"Expected all {_TEST_SENTENCES} official test sentences.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    filenames = [*(f"{split}.jsonl" for split in rows), "audit.json"]
    for filename in filenames:
        path = args.output_dir / filename
        if path.exists():
            raise FileExistsError(path)
    digests = {}
    for split, split_rows in rows.items():
        filename = f"{split}.jsonl"
        data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in split_rows).encode("utf-8")
        with (args.output_dir / filename).open("xb") as output:
            output.write(data)
        digests[filename] = hashlib.sha256(data).hexdigest()
    audit["sha256"] = digests
    audit["source_sha256"] = {f"{split}.conllu": digest for split, digest in SOURCE_SHA256}
    with (args.output_dir / "audit.json").open("x", encoding="utf-8") as output:
        json.dump(audit, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
