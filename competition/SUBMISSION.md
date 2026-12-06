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

The raw-text bake (`tokenize_dataset` in text mode) tokenized one document per Python call, pickled the tokenizer into every map task, gave each worker the same number of rows of unequal length, and then filtered rejected rows one Python dict at a time. Now:

- Text mode tokenizes each batch as a `pyarrow.Table` and writes `input_ids` as int32 and `attention_mask` as int8 (`build_text_batch_processor` in `halo/data/pipeline/text_rows.py`).
- On the stock `TokenizersBackend` path, a batch is one `encode_batch_fast` call on the Rust backend. A tokenizer that overrides `_encode_plus` keeps the per-document call.
- Where an exhaustive check of the vocabulary proves that the ids cannot change (`can_ignore_bpe_merges`), that call runs with the BPE model's `ignore_merges` on.
- Forked map workers inherit the map callable and do not unpickle the tokenizer (`_WorkerMapCallable` in `halo/data/pipeline/coordinated_map.py`).
- The map splits the rows into runs of equal characters per worker and leaves rejected documents out, so no filter pass runs (`coordinated_balanced_arrow_map`).
- The rejected-row filter of the other modes reads Arrow columns with numpy (`find_valid_rows` in `halo/data/pipeline/rejected_rows.py`).
- A local Parquet input loads through one pyarrow read into a memory-mapped Arrow IPC file (`halo/data/sources/loading.py`), and the bake loads it beside the tokenizer.
- The `bfd` pack of the bake runs on Arrow columns with numpy (`halo/data/pipeline/bfd_pack.py`).
- Maps inside `scratch_dataset_maps` skip the cache fingerprint.
- Where the backend normalizer is NFC and a text is already in NFC, or the normalizer is a one-character `Replace` that no raw-matched added token can tell apart, Python normalizes the text and the backend encodes it with no normalizer (`find_python_normalizer` in `halo/data/pipeline/text_rows.py`).

The token ids are the same bit for bit: the kit's `batch_digests` check passes on every repeat.

## Result

4,012,245.0 text-tokens/s without the change and 9,782,243.7 text-tokens/s with it, a gain of 143.81%. The conditions:

- reference row `qwen3-4b-tokenization-cpu16`, with the tokenizer of Qwen/Qwen3-4B-Instruct-2507, and the kit of `base_commit` `2edfc96f`
- CPU only: 16 map workers on CPUs 0-15, on an HF Jobs host with one RTX PRO 6000 (Intel Xeon Platinum 8559C)
- data: the first 100,000 rows of FineWeb-Edu `sample-10BT`
- 3 interleaved repeats per side; no seed, because the stage is deterministic
- every check passed on every repeat: `inputs`, `batch_digests`, `cold_launches`, `whole_launch`

Measured points:

- whole sample: 4,012,245.0 -> 9,782,243.7 text-tokens/s

The same commit on `qwen3-4b-data-processing-cpu16`, on the same host, gave 3,676.2 -> 9,197.1 input rows/s (+150.2%), and every check passed.

Tokenizer threads inside the map workers were tried and removed: on 16 pinned CPUs they were 17% to 27% slower. The later Rayon thread share in map workers, which the other optimization tracks use, made this row 12.4% slower, so it is not in this code.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

It uses CPUs only, measured on an RTX PRO 6000 node. Each measured launch took 25.5 s (head) and 41.1 s (base) from launch to exit, with the model and sample cached.

## What it builds on

Nothing. The code is new work on top of Halo's `competition` branch at `base_commit`.

## Limits

Only the raw-text mode gets faster; chat mode keeps its per-row path. The `ignore_merges` step applies only where the vocabulary check proves it: Qwen3's tokenizer passes, and Gemma 4's has conflicts and is refused. A tokenizer that overrides `_encode_plus` gets only the Arrow, worker and filter gains. Measured on the kit's FineWeb-Edu sample only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @KenWuqianghao, 2026-12-02
