# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): qwen3-4b-tokenization-cpu16
- Best-use tracks: none
- Team lead: @KenWuqianghao
- Branch of the public fork that holds the final code: work

## What changed and why

The raw-text bake (`tokenize_dataset` in text mode) tokenized one document per Python call, built Python lists for each row, and then filtered rejected rows one Python dict at a time. Now text mode tokenizes each batch of 1,000 documents as a `pyarrow.Table` and writes `input_ids` as int32 and `attention_mask` as int8 directly with `build_text_batch_processor` in `halo/data/pipeline/text_rows.py` and `coordinated_arrow_map` in `halo/data/pipeline/coordinated_map.py`. For a tokenizer on the stock `TokenizersBackend` encode path, a batch is one `encode_batch_fast` call on the Rust backend, which skips the offsets that nobody reads. A tokenizer that overrides `_encode_plus` keeps the per-document `tokenizer()` call. The rejected-row filter reads Arrow columns and finds kept rows with numpy, in `find_valid_rows` (`halo/data/pipeline/rejected_rows.py`). The token ids are the same bit for bit, and the kit's `batch_digests` check passes on every repeat.

## Result

3,697,314.6 text-tokens/s without the change and 5,275,426.2 text-tokens/s with it, a gain of 42.68%. The conditions:

- reference row `qwen3-4b-tokenization-cpu16`, with the tokenizer of Qwen/Qwen3-4B-Instruct-2507
- CPU only: 16 map workers on CPUs 0-15, in a B200 container on Modal
- data: the first 100,000 rows of FineWeb-Edu `sample-10BT`
- 3 interleaved repeats per side; no seed, because the stage is deterministic

Measured points:

- whole sample: 3,697,314.6 -> 5,275,426.2 text-tokens/s

An earlier kit run of the same commit in another B200 container gave +47.83%, from 4,762,562.5 to 7,040,696.3 text-tokens/s. Its log is in the artifacts.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

It uses CPUs only, measured on a B200 node. Each launch takes about 1 minute: 40.7 to 52.3 s with the model and sample cached.

## What it builds on

Nothing. The code is new work on top of Halo's `competition` branch at `base_commit`.

## Limits

Only the raw-text mode gets faster; chat mode is unchanged. The stage is now about 90% tokenizer time, so the row's pinned `hf` backend limits further gains. A tokenizer that overrides `_encode_plus` gets only the Arrow and filter gains. Measured on Qwen3-4B's tokenizer only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @KenWuqianghao, 2026-12-02
