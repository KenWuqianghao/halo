"""Verify paired case coverage and aggregate the MASSIVE reports."""

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

root = Path(sys.argv[1])
index = json.loads((root / "paired.json").read_text())
seeds = index["seeds"]
ids = index["case_ids"]
if len(ids) != len(set(ids)):
    raise ValueError("Duplicate case IDs in paired reports")
runs = {}
for model, seed_paths in index["reports"].items():
    model_runs = runs[model] = {}
    for seed in seeds:
        report = json.loads((root / seed_paths[str(seed)]).read_text())
        if [case["id"] for case in report["cases"]] != ids:
            raise ValueError(f"Unexpected case coverage for {model}, seed {seed}")
        model_runs[seed] = report

base = runs["base"]
summary = {}
for model, arm in runs.items():
    if model == "base":
        continue
    scenarios = defaultdict(Counter)
    totals = Counter()
    deltas = Counter()
    per_seed = {}
    generated = [[], []]
    durations = [[], []]
    for seed in seeds:
        before, after = base[seed], arm[seed]
        for key in ("decoding", "data", "model"):
            if before[key] != after[key]:
                raise ValueError(f"Mismatched {key} for {model}, seed {seed}")
        per_seed[seed] = {"base": before["metrics"], "adapter": after["metrics"]}
        for side, report in enumerate((before, after)):
            generated[side].extend(case["output_tokens"] for case in report["cases"])
            durations[side].append(report["metrics"]["generation_seconds"])
        for x, y in zip(before["cases"], after["cases"], strict=True):
            if x["answer"] != y["answer"] or x["scenario"] != y["scenario"]:
                raise ValueError(f"Unmatched answer or scenario for {x['id']}")
            outcome = {"count": 1}
            for tag, row in (("base", x), ("adapter", y)):
                for key in (
                    "joint_correct",
                    "intent_correct",
                    "valid",
                    "raw_json_valid",
                    "catalog_valid",
                    "grounded_valid",
                    "truncated",
                    "slot_true_positive",
                    "slot_predicted",
                    "slot_expected",
                ):
                    outcome[f"{tag}_{key}"] = row[key]
            outcome["common_valid"] = x["valid"] and y["valid"]
            outcome["wins"] = y["joint_correct"] and not x["joint_correct"]
            outcome["losses"] = x["joint_correct"] and not y["joint_correct"]
            deltas[x["id"]] += y["joint_correct"] - x["joint_correct"]
            totals.update(outcome)
            scenarios[x["scenario"]].update(outcome)

    rng = random.Random(120204)
    observations = [deltas[case_id] for case_id in ids]
    draws = sorted(sum(rng.choices(observations, k=len(ids))) / totals["count"] for _ in range(10_000))
    summary[model] = {
        "totals": totals,
        "scenarios": dict(scenarios),
        "base_mean_generation_seconds": mean(durations[0]),
        "adapter_mean_generation_seconds": mean(durations[1]),
        "base_median_generated_tokens": median(generated[0]),
        "adapter_median_generated_tokens": median(generated[1]),
        "mean_base_macro_f1": mean(report["base"]["intent_macro_f1"] for report in per_seed.values()),
        "mean_adapter_macro_f1": mean(report["adapter"]["intent_macro_f1"] for report in per_seed.values()),
        "base_slot_micro_f1": (
            2 * totals["base_slot_true_positive"] / (totals["base_slot_predicted"] + totals["base_slot_expected"])
        ),
        "adapter_slot_micro_f1": (
            2
            * totals["adapter_slot_true_positive"]
            / (totals["adapter_slot_predicted"] + totals["adapter_slot_expected"])
        ),
        "paired_question_bootstrap_95pct": [draws[250], draws[9749]],
        "per_seed": per_seed,
    }
sys.stdout.write(json.dumps(summary, indent=2) + "\n")
