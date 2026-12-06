"""Freeze the balanced ARC-Challenge diagnostic used during VSR selection."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

LABELS = "ABCD"
SOURCE_SHA = "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"
SELECTED_SHA = "6f4038780447ec7d4e46a78a6ab1131e98d1f5f5dfb6ca5b7409b39aae0b8d2d"


def order(row):
    return hashlib.sha256(f"halo-vsr-arc-guard-v1:{row['id']}".encode()).digest()


def freeze(source, output):
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SOURCE_SHA:
            raise ValueError("The ARC-Challenge shard does not match its pinned hash.")
    groups = {label: [] for label in LABELS}
    for row in pq.read_table(source).to_pylist():
        alternatives = row["choices"]
        choice_labels, text = alternatives["label"], alternatives["text"]
        if len(choice_labels) != 4 or row["answerKey"] not in choice_labels:
            continue
        label = LABELS[choice_labels.index(row["answerKey"])]
        groups[label].append({"id": row["id"], "question": row["question"], "choices": text, "label": label})
    selected = sorted([row for rows in groups.values() for row in sorted(rows, key=order)[:16]], key=order)
    hashes = ("\n".join(row["id"] for row in selected) + "\n").encode()
    if len(selected) != 64 or hashlib.sha256(hashes).hexdigest() != SELECTED_SHA:
        raise ValueError("The selected ARC-Challenge questions differ from the fixed guard.")
    with output.open("x", encoding="utf-8") as stream:
        stream.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in selected)
    sys.stdout.write(f"Prepared {len(selected)} fixed ARC-Challenge questions.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    freeze(args.source, args.output)
