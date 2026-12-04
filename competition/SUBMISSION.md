# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): gpt-oss-20b-tokenization-cpu16
- Best-use tracks: none
- Team lead: @KenWuqianghao
- Branch of the public fork that holds the final code: submit/opt-gpt-oss

## What changed and why

`tokenize_dataset` in text mode maps each batch as a `pyarrow.Table`. `build_text_batch_processor` in `halo/data/pipeline/text_rows.py` writes `input_ids` as int32 and `attention_mask` as int8. An empty or non-string text is left out of the map. Text mode does not run a second filter pass. `coordinated_balanced_arrow_map` in `halo/data/pipeline/coordinated_map.py` splits the rows by character count. A stock fast tokenizer encodes one batch with one `encode_batch_fast` call. A tokenizer that overrides `_encode_plus` keeps one `tokenizer()` call per document. A multi-worker map turns tokenizer threads on in each worker through `_MapWorkerCall`. The parent process stays serial. The token ids match the base commit. The kit check `batch_digests` passed on every repeat.

## Result

5680383.8 text-tokens/s without the change and 13717230.0 text-tokens/s with it, a gain of 141.48%. The conditions:

- reference row `gpt-oss-20b-tokenization-cpu16`, with the tokenizer of openai/gpt-oss-20b
- CPU only: 16 map workers on CPUs 0-15, in a B200 container on Modal
- data: the first 100,000 rows of FineWeb-Edu `sample-10BT`
- 3 interleaved repeats per side
- seed: null
- measured head: 2ede56a9f8b08ce12501d91affa71ecce355440e
- the compare of 8 launches took 240.7 s

Measured points:

- whole sample: 5680383.8 -> 13717230.0 text-tokens/s

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-tokenization-cpu16
```

It uses CPUs only. It was measured on a B200 node. The manifest allows 1 minute for the command.

## What it builds on

Nothing. The code is new work on top of Halo's `competition` branch at `base_commit`.

## Limits

The parent process stays serial. A map with one process does not turn tokenizer threads on. Chat mode is unchanged. A tokenizer that overrides `_encode_plus` stays on the per-document path. Measured on the tokenizer of openai/gpt-oss-20b only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @KenWuqianghao, 2026-12-02
