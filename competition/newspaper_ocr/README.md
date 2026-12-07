# Bilingual newspaper OCR correction

Nemotron corrects one historical Irish-English newspaper line at a time. Both model arms may return `<unchanged>` to copy the original line. The corpus character error rate counts insertions, deletions and substitutions over all reference characters. Word error rate and edits to already-correct lines use the same outputs.

An Gaodhal supplies 6,438 official training lines and 716 official test lines. Preparation keeps the official test partition. It removes lower-priority rows when either side of the pair matches normalized text or shares at least 12 character four-grams at Jaccard similarity of at least 0.8. It reserves 256 development lines from the eligible training rows before a second overlap pass. [An Gaodhal](https://huggingface.co/datasets/ancatmara/an-gaodhal-ocr-correction) · [Dereza, Ní Chonghaile and Wolf, 2024](https://aclanthology.org/2024.lt4hala-1.9/)

## Run on Modal

The development job scores the base, trains a Halo adapter, and scores the adapter on the same H100. The test job uses the saved adapter for three paired greedy passes. Its development character error must improve by at least 10% relative to the base and fall below the raw OCR error.

```bash
PYTHONPATH="$PWD" uvx --from modal modal run --detach competition/newspaper_ocr/modal_run.py \
  --run-id newspaper-example --phase dev --output /tmp/newspaper-dev.json
PYTHONPATH="$PWD" uvx --from modal modal run --detach competition/newspaper_ocr/modal_run.py \
  --run-id newspaper-example --phase test --output /tmp/newspaper-test.json
```

The prepared split hashes and raw generations stay in the private Modal Volume. The dataset revision and source file digests are in [prepare.py](prepare.py). Its source is under CC BY-SA 4.0. The pinned model and training settings are in [train.yaml](train.yaml).

## Score an existing checkpoint in the Halo image

Save the pinned train and test Parquet files as `train.parquet` and `test.parquet` in `/tmp/an-gaodhal`. Use the full source files from the [pinned revision](https://huggingface.co/datasets/ancatmara/an-gaodhal-ocr-correction/tree/db839248875fd87c5a533ccb4e9f9d6cfd8ca2a6/data).

```bash
python -m competition.newspaper_ocr.prepare --source /tmp/an-gaodhal --output /tmp/newspaper-ocr --include-test
python -m competition.newspaper_ocr.evaluate --data /tmp/newspaper-ocr/test.jsonl \
  --seed 42 --output /tmp/newspaper-base-42.json
```

For the adapted model, use a new output path and pass `--adapter` with the checkpoint directory or Hub ID. The same prepared train file is the input to `python scripts/training/sft.py competition/newspaper_ocr/train.yaml`.
