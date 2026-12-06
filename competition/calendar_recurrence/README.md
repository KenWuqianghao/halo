# Calendar recurrence rules with Gemma 4 E2B

Gemma writes a date-only RFC 5545 RRULE from a scheduling request. The scorer expands the returned rule and compares the full list of occurrence dates with an independent calendar calculation. It accepts different rules that produce the same dates.

Each split has its own start years and prompt wording. Weekly intervals and weekday pairs, monthly intervals and month days, and monthly weekday ordinals are partitioned by split. The yearly cases share the February 29 rule family with different start years. Training uses only the training file. Use development cases to measure headroom and select the recipe, then score the frozen test cases.

## Reproduce the data

Run from the checkout in the Halo image. Use a mounted scratch directory for a run you want to keep after the container exits.

```bash
python -m competition.calendar_recurrence.cases --split train --count 768 --output /tmp/gemma-calendar/train.jsonl
python -m competition.calendar_recurrence.cases --split dev --count 48 --output /tmp/gemma-calendar/dev.jsonl
python -m competition.calendar_recurrence.cases --split test --count 192 --output /tmp/gemma-calendar/test.jsonl
sha256sum /tmp/gemma-calendar/{train,dev,test}.jsonl
```

| File | SHA-256 |
| --- | --- |
| Train | `4975e61bbf3654588b6b242a800041ad85030653d6e37ff92a5051733231764f` |
| Development | `96f30dce12c3d58c96eb040f2fb550087cb3ab604891ee70e69d7e9bcc0144bd` |
| Test | `0ec7a464266b5c7d07acac822f61627505389d3427f6cb4537078bf3d4e2e2db` |

## Run the development check

The recipe pins `google/gemma-4-E2B-it` and uses eager attention for the checkpoint's audio tower. The rows contain text only. The evaluator runs greedy decoding with the bundled chat template and reports overall and per-family counts.

```bash
python -m competition.calendar_recurrence.evaluate \
  --data /tmp/gemma-calendar/dev.jsonl --split dev --output /tmp/gemma-calendar/base-dev.json
python scripts/training/sft.py competition/calendar_recurrence/train.yaml
```

Run the same evaluation command with `--adapter` set to the saved LoRA checkpoint and a new output path. To score the test set after selecting a checkpoint, use the same settings and supply the test file and `--split test` on both runs. The full test set stays outside the trainer input.

## Run the development check on Modal

This runs the same 48 development cases on an H100 with a ten-minute timeout and writes the results to a local file.

```bash
uvx --from modal modal run competition/calendar_recurrence/modal_baseline.py --output /tmp/gemma-calendar/base-dev.json
```

## Compare the checkpoint with base Gemma

Pass a unique run ID to train on the 768 training rows and score the resulting adapter against base Gemma on the frozen test split. The Modal function runs on one H100 with a 40-minute timeout. The checkpoint and per-case results stay in the private `halo-sz-gemma-calendar` volume.

```bash
uvx --from modal modal run --detach competition/calendar_recurrence/modal_baseline.py \
  --run-id calendar-paired --output /tmp/gemma-calendar/paired.json
```

Both models use greedy decoding with the same batch size. The runner repeats the comparison with seeds 42, 43, and 44. It also checks the first 100 ARC-Challenge test questions with seed 42 for changes in general multiple-choice accuracy.
