# Gemma 4 E2B on CORD v2 receipts

The model reads a receipt image and returns JSON with the printed total and menu lines.
Each item holds a name, quantity, and line total. Missing annotations become JSON nulls.
The score preserves repeated lines and compares complete item tuples as a multiset.
It also records exact receipts, annotated receipt totals, and valid JSON.

The prepared data uses the official CORD v2 partitions. The builder excludes a training or
validation receipt when it matches an image from an earlier held-out partition by byte digest
or by a near image difference hash with identical canonical labels. The held-out test retains
all official rows. The receipt images and annotations are from Clova AI's CORD v2 release
under CC BY 4.0. [Pinned dataset](https://huggingface.co/datasets/naver-clova-ix/cord-v2/tree/7f0115a4b758a71d6473b8d085751692da2fef98) · [CORD labels and attribution](https://github.com/clovaai/cord)

## Reproduce

Run the preparation job before reserving a GPU. It caches the pinned public dataset and model
in the `halo-sz-gemma-cord` Modal Volume. The CPU audit verifies the prepared data and runs the
same Halo VLM collator that builds the training labels.

```bash
export PYTHONPATH="$PWD"
modal run --detach competition/receipt_extraction/modal_run.py \
  --phase prepare --output /tmp/cord-prepared.json
modal run --detach competition/receipt_extraction/modal_run.py \
  --phase audit --output /tmp/cord-audit.json
modal run --detach competition/receipt_extraction/modal_run.py \
  --phase pilot --run-id cord-dev --output /tmp/cord-dev.json
modal run --detach competition/receipt_extraction/modal_run.py \
  --phase test --run-id cord-test --train-from cord-dev --output /tmp/cord-test.json
```

The runner uses the public Halo Hopper 1.3.0 image with the checkout mounted at
`/workspace`. The validation job trains on one H100 and saves an adapter. The test job
compares the base model and frozen adapter over three greedy seeds and runs ARC-Challenge
on a fixed 100-question subset. Those repeats use the same test receipts.

The evaluator runs inside the Halo image. For the data prepared at the default volume mount,
invoke it from the checkout root.

```bash
python -m competition.receipt_extraction.evaluate \
  --data /mnt/halo-cord/data/test.jsonl --split test \
  --seed 42 --output /tmp/cord-evaluation.json
```

Add `--adapter /path/to/adapter` to score the trained configuration. The score uses the
normalized strings as annotated. It retains currency marks and grouping separators, and
reports null totals separately from annotated totals. CORD v2 covers receipts collected
in Indonesia and excludes merchant identity and payment metadata.
