# Inkling 2 Mini log templates

The input is one rendered log message. The target replaces each runtime value with `<*>`
and preserves the literal text. An example from a fixed message keeps the entire line.

`sources.tsv` lists each project's split, SPDX license, and Git revision. The data builder parses
the Python files with `ast` and uses supported `logging` calls with string literals, positional
percent formats, and f-strings. It renders values from deterministic synthetic pools. Each
project belongs to one split. The builder removes normalized exact matches and template pairs
with at least 0.88 character similarity across splits. It keeps source file provenance in each row.

Score exact templates first. The scorer also counts recovered character spans, and compares a
regular expression baseline that masks URLs, paths, addresses, and common numeric formats.
ARC-Challenge checks general multiple-choice performance on a fixed 100-row subset.

## Reproduce

Run the builder with Python 3.12. It downloads the pinned source archives. A separate `--sources`
directory can supply checkouts of those same revisions.

```bash
python3.12 -m competition.log_templates.cases --output /tmp/inkling-log-templates-data
export INKLING_LOG_DATA=/tmp/inkling-log-templates-data
export PYTHONPATH="$PWD"
modal run --detach competition/log_templates/modal_run.py \
  --run-id inkling-log-dev --output /tmp/inkling-log-dev.json
modal run --detach competition/log_templates/modal_run.py \
  --run-id inkling-log-test --train-from inkling-log-dev --output /tmp/inkling-log-test.json
```

The runner expects a Modal Volume named `halo-sz-inkling-units`. It uses the public Halo Hopper 1.3.0
image with the checkout mounted at `/workspace`. The development run saves the adapter in the volume.
The held-out run checks all three dataset digests and scores the base model and that adapter for three
greedy evaluation seeds. Those repetitions measure repeatability over the same cases.

Run the evaluator inside the Halo image, from the checkout root.

```bash
python -m competition.log_templates.evaluate --data /path/to/test.jsonl \
  --split test --output /tmp/inkling-log-score.json --seed 42 --arc
```

Add `--adapter /path/to/checkpoint` for the trained configuration. The evaluator accepts a Hub
dataset ID with `--data-revision` and a Hub adapter ID with `--adapter-revision`.

## Limits

The data pairs public source templates with synthetic runtime values. The renderer approximates some
original format directives, including field width and precision. Some rendered messages
could come from several source calls and the caller's original formatting syntax is unavailable.
The score measures agreement with the dataset's canonical spans. Live logs, log grouping,
multiline events, and unknown formatting conventions need separate evaluation.
