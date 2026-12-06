"""Prepare isolated ContractNLI splits for Halo SFT and evaluation."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

ARCHIVE_URL = "https://stanfordnlp.github.io/contract-nli/resources/contract-nli.zip"
ARCHIVE_SHA256 = "e03fc77bbf8b53e2976a250e81d8a294bc3d5e5fb014521e477dee9340d6287b"
_SPLIT_PRIORITY = ("test", "dev", "train")
_CHOICES = {"Entailment": "E", "Contradiction": "C", "NotMentioned": "N"}
_SYSTEM = (
    "Read the contract and decide each statement. E means the contract entails it. C means the contract "
    "contradicts it. N means the contract leaves it undetermined. Cite the numbered spans that justify "
    "each E or C decision. Give an empty citation list for N. Return a JSON object whose keys are the "
    'statement numbers and whose values are [decision, citation list], for example {"1":["E",[2,4]],'
    '"2":["C",[1]],"3":["N",[]]}. Include all statement numbers.'
)


def _fingerprint(text: str) -> tuple[str, set[tuple[str, ...]]]:
    words = re.findall(r"\w+", text.casefold())
    return " ".join(words), set(zip(*(words[offset:] for offset in range(5)), strict=False))


def _matches(left: tuple[str, set], right: tuple[str, set]) -> bool:
    if left[0] == right[0]:
        return True
    first, second = left[1], right[1]
    overlap = len(first & second)
    if overlap < 100:
        return False
    return 100 * overlap >= 65 * (len(first) + len(second) - overlap) or 100 * overlap >= 85 * min(
        len(first), len(second)
    )


def audit_splits(documents: dict[str, list[dict]]) -> tuple[dict[str, list[dict]], list[dict]]:
    """Preserve test documents and remove duplicates in lower-priority splits."""
    kept: dict[str, list[dict]] = {}
    removed = []
    higher_priority = []
    for split in _SPLIT_PRIORITY:
        kept[split] = []
        current = []
        for doc in sorted(documents[split], key=lambda doc: doc["id"]):
            fingerprint = _fingerprint(doc["text"])
            for previous_split, previous_id, previous_fingerprint in higher_priority:
                if _matches(fingerprint, previous_fingerprint):
                    removed.append(
                        {"split": split, "id": doc["id"], "matches_split": previous_split, "matches_id": previous_id}
                    )
                    break
            else:
                kept[split].append(doc)
                current.append((split, doc["id"], fingerprint))
        higher_priority.extend(current)
    return kept, removed


def contract_messages(doc: dict, statements: dict[str, str]) -> list[dict[str, str]]:
    """Keep the full text and add a citation number to each annotated span."""
    text = doc["text"]
    parts = []
    cursor = 0
    for index, (start, end) in enumerate(doc["spans"], 1):
        if not cursor <= start < end <= len(text):
            raise ValueError(f"Invalid numbered span {index} on contract {doc['id']}.")
        if gap := text[cursor:start].strip():
            parts.append(gap)
        parts.append(f"[{index}] {text[start:end].strip()}")
        cursor = end
    if tail := text[cursor:].strip():
        parts.append(tail)
    sections = ["Contract", *parts, "", "Statements"]
    sections.extend(f"{number}. {statement}" for number, statement in statements.items())
    return [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": "\n".join(sections)}]


def _record(doc: dict, labels: dict, split: str) -> dict:
    keys = sorted(labels, key=lambda key: int(key.rsplit("-", 1)[1]))
    statements = {str(number): labels[key]["hypothesis"] for number, key in enumerate(keys, 1)}
    (annotations,) = doc["annotation_sets"]
    gold = {}
    for number, key in enumerate(keys, 1):
        annotation = annotations["annotations"][key]
        choice = _CHOICES[annotation["choice"]]
        spans = sorted(index + 1 for index in annotation["spans"])
        if bool(spans) != (choice != "N") or any(not 1 <= index <= len(doc["spans"]) for index in spans):
            raise ValueError(f"Invalid annotated evidence for {doc['id']} and {key}.")
        gold[str(number)] = [choice, spans]
    messages = contract_messages(doc, statements)
    if split == "train":
        messages.append({"role": "assistant", "content": json.dumps(gold, separators=(",", ":"))})
        return {"prompt": messages}
    return {
        "document_id": doc["id"],
        "source": doc["document_type"],
        "span_count": len(doc["spans"]),
        "prompt": messages,
        "gold": gold,
    }


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def prepare(archive: Path, output: Path, include_test: bool = False) -> dict:
    """Write fresh JSONL files and record the source and split digests."""
    source_hash = sha256(archive)
    if source_hash != ARCHIVE_SHA256:
        raise ValueError(f"ContractNLI archive hash mismatch: {source_hash}.")
    with ZipFile(archive) as source:
        raw = {split: json.loads(source.read(f"contract-nli/{split}.json")) for split in _SPLIT_PRIORITY}
    document_ids = [doc["id"] for split in raw.values() for doc in split["documents"]]
    if len(set(document_ids)) != len(document_ids):
        raise ValueError("ContractNLI document IDs must be unique across all splits.")
    partitions, removed = audit_splits({split: dataset["documents"] for split, dataset in raw.items()})
    if any(not docs for docs in partitions.values()):
        raise ValueError("Every audited split must have at least one document.")
    output.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for split, docs in partitions.items():
        if split == "test" and not include_test:
            continue
        path = output / f"{split}.jsonl"
        with path.open("x", encoding="utf-8") as target:
            for doc in docs:
                target.write(json.dumps(_record(doc, raw[split]["labels"], split), ensure_ascii=False) + "\n")
        hashes[split] = sha256(path)
    audit = {
        "archive_sha256": source_hash,
        "counts": {split: len(docs) for split, docs in partitions.items()},
        "removed": removed,
        "split_sha256": hashes,
    }
    with (output / "audit.json").open("x", encoding="utf-8") as target:
        json.dump(audit, target, indent=2)
        target.write("\n")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-test", action="store_true")
    args = parser.parse_args()
    prepare(args.archive, args.output, args.include_test)


if __name__ == "__main__":
    main()
