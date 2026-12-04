# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): muse-glimmer-30b-tokenization-cpu16
- Best-use tracks: none
- Team lead: @KenWuqianghao
- Branch of the public fork that holds the final code: submit/opt-meta

## What changed and why

The raw-text bake (`tokenize_dataset` in text mode) tokenized one document per Python call, filtered rejected rows one Python dict at a time, and sent the tokenizer to each map worker as a pickle. The changes:

1. Text mode maps each batch of documents as a `pyarrow.Table` and writes `input_ids` as int32 and `attention_mask` as int8 (`build_text_batch_processor` in `halo/data/pipeline/text_rows.py`). For a tokenizer on the stock `TokenizersBackend` encode path, a batch is one `encode_batch_fast` call on the Rust backend.
2. The map leaves out the rows that the rejected-row filter would drop, so text mode needs no filter pass. The remaining filter finds kept rows over Arrow columns with numpy (`find_valid_rows` in `halo/data/pipeline/rejected_rows.py`).
3. Forked map workers inherit the map callable and do not unpickle the tokenizer (`_WorkerMapCallable` in `halo/data/pipeline/coordinated_map.py`).
4. The raw-text map gives each worker an equal share of characters, in runs of at most 1,000 rows (`balance_row_runs`).
5. Maps inside `scratch_dataset_maps` skip the cache fingerprint of the captured tokenizer.
6. A local parquet file loads through a cached Arrow IPC stream (`halo/data/sources/loading.py`), and the bake loads the tokenizer and the dataset in two threads.
7. BFD packing runs on Arrow columns (`halo/data/pipeline/bfd_pack.py`).
8. Each forked map worker turns the Rust tokenizer threads on, with a Rayon pool of its share of two threads per usable CPU (`_MapWorkerCall` and `_rayon_threads_per_worker` in `coordinated_map.py`). The parent keeps the threads off.

A pool of 16 threads in each worker made this row 1.247x slower than threads off. The share of two threads per CPU made it 1.116x faster than threads off. Both Muse `tokenizer.json` files already set `ignore_merges`, so Halo's `ignore_merges` fast path does not engage. The token ids are the same bit for bit: the kit's `batch_digests` check passes on every repeat.

## Result

6,037,020.9 text-tokens/s without the change and 12,961,152.9 text-tokens/s with it, a gain of 114.69%. The conditions:

- reference row `muse-glimmer-30b-tokenization-cpu16`, with the tokenizer of meta-models/Muse-Glimmer-30B
- CPU only: 16 map workers on CPUs 0-15, in a B200 container on Modal
- data: the first 100,000 rows of FineWeb-Edu `sample-10BT`
- 3 interleaved repeats per side; no seed, because the stage is deterministic
- checks passed on every repeat: `inputs`, `batch_digests`, `cold_launches`, `whole_launch`

Measured points:

- whole sample: 6,037,020.9 -> 12,961,152.9 text-tokens/s

The same code with the tokenizer threads off (commit `0a429667`) gave +86.94% in another B200 container.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-tokenization-cpu16
```

It uses CPUs only, measured on a B200 node. One launch of commit `0a429667` from an empty scratch root and HF cache took 134 s in a Modal CPU container, the download and the data build included.

## What it builds on

Nothing. The code is new work on top of Halo's `competition` branch at `base_commit`.

## Limits

Only the raw-text mode gets faster; chat mode is unchanged. A tokenizer that overrides `_encode_plus` stays on the per-document path. Measured on the tokenizer of meta-models/Muse-Glimmer-30B only, on Modal containers. The tokenizer load is unchanged, because all of it is inside transformers.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @KenWuqianghao, 2026-12-02
