# Unit conversion with Inkling 2 Mini

Inkling returns a JSON object with the value in the requested unit or an error that identifies an ambiguous unit or incompatible dimensions. A success must give the requested unit and the exact rounded value. The data covers linear and compound quantities, absolute temperatures, and temperature differences.

The dataset generator derives labels with rational arithmetic. It reserves unordered conversion pairs and prompt templates by split. The benchmark measures synthetic requests with explicit rounding and unit names. The independent audit checks the numeric and dimensional labels against Pint 0.25.2. The ambiguity labels follow the task's stated convention for unspecified customary units.

## Build the data

```bash
python -m competition.unit_conversion.cases --split train --count 960 --output /tmp/inkling-units/train.jsonl
python -m competition.unit_conversion.cases --split dev --count 60 --output /tmp/inkling-units/dev.jsonl
python -m competition.unit_conversion.cases --split test --count 192 --output /tmp/inkling-units/test.jsonl
sha256sum /tmp/inkling-units/{train,dev,test}.jsonl
```

| Split | SHA-256 |
| --- | --- |
| Training | `516d2252c418fbd9417f201fe2b82e18340b1e44e9705f8466d498c618fc4de2` |
| Development | `efa6c94365ce435836622b760012ae50cb9e0eb367c48874dcb628eb1d700f17` |
| Test | `c5feeafe6a3d2d25adc65a4fe573054c23ca6c3e4695dc2d917bcf68d17f90d7` |

```bash
uv run --no-project --with pint==0.25.2 python -m competition.unit_conversion.audit
```

## Train and evaluate in the Halo image

The recipe uses attention LoRA on the pinned, public Inkling 2 Mini checkpoint and keeps the experts frozen. Both evaluation paths use the bundled chat template, direct-answer mode, and the same decoding settings.

```bash
python scripts/training/sft.py competition/unit_conversion/train.yaml
python -m competition.unit_conversion.evaluate --data /tmp/inkling-units/test.jsonl \
  --split test --seed 42 --output /tmp/inkling-units/base-42.json
```

Run the same evaluation with `--adapter` set to the saved checkpoint and a different output path. The Modal runner trains and evaluates both models on one H200. It records results for three paired greedy evaluations and scores the first 100 ARC-Challenge test questions once per model.

```bash
uvx --from modal modal run --detach competition/unit_conversion/modal_run.py \
  --run-id unit-conversion-paired --output /tmp/inkling-units/paired.json
```
