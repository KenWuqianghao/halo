# Qwen3 0.6B multi-label emotion tagging

The input is a Reddit comment from GoEmotions. The model returns a JSON list of labels from
the original set of 27 emotions and neutral. The evaluator reports macro-F1 across all labels,
micro-F1, exact label sets, valid JSON and per-label counts.

The builder uses the official simplified splits and excludes overlapping training and validation
examples against higher-priority splits. It retains the official held-out test rows. The
development comparison chooses the adapter before the held-out evaluation. The released data is
Apache 2.0. [Pinned GoEmotions release](https://huggingface.co/datasets/google-research-datasets/go_emotions/tree/add492243ff905527e67aeb8b80c082af02207c3)

## Reproduce

The preparation script requires Python 3.12 and PyArrow. The Modal runner uses the public Hopper
1.3.0 image and a private Volume named `halo-sz-qwen-contract-evidence` for the model cache,
checkpoint and scoring receipts. Its local input directory contains the prepared JSONL and audit.

```bash
python -m competition.goemotions.cases --output-dir /tmp/goemotions-data
export GOEMOTIONS_DATA=/tmp/goemotions-data
export PYTHONPATH="$PWD"
modal run --detach competition/goemotions/modal_run.py \
  --run-id emotions-dev --output /tmp/emotions-dev.json
modal run --detach competition/goemotions/modal_run.py \
  --run-id emotions-test --train-from emotions-dev --output /tmp/emotions-test.json
```

Use `competition/goemotions/train.yaml` with the prepared train split. The evaluator
can score a prepared split in the Halo image.

```bash
python -m competition.goemotions.evaluate --data /tmp/goemotions/test.jsonl \
  --split test --batch-size 64 --seed 42 --output /tmp/emotions-score.json
```

Supply `--adapter /path/to/adapter` for the trained arm. Add `--arc` for the optional
general diagnostic. The greedy repetitions use the same test comments. The benchmark
measures agreement with GoEmotions annotations on this source.
