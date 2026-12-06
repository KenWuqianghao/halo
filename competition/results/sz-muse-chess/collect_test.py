"""Verify all frozen test slices and score the paired model predictions."""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from statistics import median

from competition.muse_chess.score import load_jsonl, score_board, score_run

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run", default="heldout-v1")
parser.add_argument("--data", required=True, type=Path, help="Frozen, staged test.jsonl manifest.")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()
RUN = ROOT / args.run
PARTS = 4
selected = json.loads((ROOT / "dev-comparison/selection-frozen.json").read_bytes())

raw = args.data.read_bytes()
if hashlib.sha256(raw).hexdigest() != selected["test_manifest_sha256"]:
    raise ValueError("The local test data differs from the frozen test manifest.")
cases = load_jsonl(args.data)
lines = raw.splitlines(keepends=True)
predictions = {"base": [], "adapter": []}
generations = {"base": {}, "adapter": {}}
protocols = []
for index in range(PARTS):
    part = json.loads((RUN / f"part-{index}.json").read_bytes())
    protocol = part["protocol"]
    protocols.append(protocol)
    width = len(lines) // PARTS
    portion = lines[index * width : (index + 1) * width]
    if protocol["split_sha256"] != hashlib.sha256(b"".join(portion)).hexdigest():
        raise ValueError(f"Part {index} used different test rows.")
    if protocol["max_new_tokens"] != selected["heldout_max_new_tokens"]:
        raise ValueError(f"Part {index} used a different token cap.")
    if protocol["adapter_sha256"] != selected["adapter_sha256"] or protocol["seed"] != args.seed:
        raise ValueError(f"Part {index} used a different adapter or seed.")
    if any(value != protocols[0][key] for key, value in protocol.items() if key != "split_sha256"):
        raise ValueError(f"Part {index} used different evaluation settings.")
    expected_ids = [json.loads(line)["id"] for line in portion]
    for side in predictions:
        decoded = [json.loads(line) for line in part[side].splitlines()]
        if [row["id"] for row in decoded] != expected_ids:
            raise ValueError(f"Part {index} {side} predictions are out of order.")
        predictions[side].extend(decoded)
    for line in part["generation"].splitlines():
        row = json.loads(line)
        if row["id"] in generations[row["side"]] or row["id"] not in expected_ids:
            raise ValueError(f"Unexpected or duplicate generation ID in part {index}.")
        generations[row["side"]][row["id"]] = row

report = score_run(cases, predictions["adapter"], predictions["base"])
for side, rows in predictions.items():
    if set(generations[side]) != {row["id"] for row in rows}:
        raise ValueError(f"Missing {side} generation rows.")
    (RUN / f"{side}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
report["generation"] = {
    side: {
        "capped": sum(row["hit_limit"] for row in results.values()),
        "median_tokens": median(row["tokens"] for row in results.values()),
    }
    for side, results in generations.items()
}
by_side = {side: {row["id"]: row["text"] for row in rows} for side, rows in predictions.items()}
paired_deltas = []
for case in cases:
    exact = {side: score_board(case["piece_placement"], texts[case["id"]])["exact"] for side, texts in by_side.items()}
    paired_deltas.append(int(exact["adapter"]) - int(exact["base"]))
rng = random.Random(42)
samples = sorted(sum(rng.choices(paired_deltas, k=len(cases))) / len(cases) for _ in range(10000))
report["paired_exact_bootstrap_ci95"] = [samples[249], samples[9749]]
report["protocols"] = protocols
report["checkpoint"] = selected["selected_checkpoint"]
report["frozen_adapter_sha256"] = selected["adapter_sha256"]
(RUN / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
sys.stdout.write(
    json.dumps(
        {
            "base": report["base"]["overall"],
            "adapter": report["candidate"]["overall"],
            "paired": report["paired"]["overall"],
            "generation": report["generation"],
            "paired_exact_bootstrap_ci95": report["paired_exact_bootstrap_ci95"],
        },
        indent=2,
    )
    + "\n"
)
