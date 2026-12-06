# Document relation extraction with GPT-OSS 20B

The input is a document and a list of numbered entities with their matching mentions. The model returns all directed triples from a fixed relation catalog. Each triple contains the source entity number, relation ID, and destination entity number. The catalog contains the 16 most frequent relations in the retained training data.

Preparation keeps the official Re-DocRED test documents and removes lower-priority duplicate or near-duplicate documents across splits. The audit records retained counts, source revisions, and SHA-256 digests. The data come from the pinned Re-DocRED release, with relation names from the original DocRED ontology. [Re-DocRED release](https://github.com/tonytan48/Re-DocRED/tree/ccfb54f5ddf5836027c87badda10f6dfc56efaac) · [DocRED ontology](https://github.com/thunlp/DocRED/blob/7985b4e0371e6c61a756feb41b7b27becf71c666/data/rel_info.json.gz)

## Train and evaluate

Run the commands in the public Halo Hopper image on an H100. Set the scratch paths outside the checkout. The preparation command downloads and verifies the public data. Training validates the rendered example lengths before loading the model.

```bash
python -m competition.redocred.data --output-dir "$scratch/data"
python -m competition.redocred.train --data "$scratch/data/train.jsonl" --output "$scratch/train"
python -m competition.redocred.evaluate --input "$scratch/data/dev_screen.jsonl" \
  --output "$scratch/dev" --adapter "$adapter" --seeds 42 --batch-size 4 --max-new-tokens 1536
```

Use the development screen and the fixed ARC-Challenge diagnostic to select a checkpoint before running the test. The test measures exact micro F1 over directed triples. Invalid responses and truncation count as missing predictions. The reports record per-relation counts and recall on relations whose entities appear in different sentences. Both arms use the same prompts and scoring rules. [Pinned GPT-OSS checkpoint](https://huggingface.co/openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee)

```bash
python -m competition.redocred.arc_guard --source "$arc_parquet" \
  --adapter "$adapter" --output "$scratch/arc.json"
python -m competition.redocred.evaluate --input "$scratch/data/test.jsonl" \
  --output "$scratch/test" --adapter "$adapter" --seeds 42,43,44 \
  --temperature 0.2 --batch-size 4 --max-new-tokens 1536
```
