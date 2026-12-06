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

Halo's raw-text bake (`tokenize_dataset` in text mode) encoded one document per Python call and sent every map worker a pickled tokenizer. It also gave the workers equal row counts of unequal text, and dropped rejected rows in a second pass. Now the bake encodes each Arrow batch in one `encode_batch_fast` call on the Rust backend and writes `input_ids` as int32 (`build_text_batch_processor` in `halo/data/pipeline/text_rows.py`). Forked map workers inherit the map callable, each worker gets runs of rows with equal character counts, and rejected documents never enter the output, so no filter pass runs (`coordinated_balanced_arrow_map` in `halo/data/pipeline/coordinated_map.py`). The local Parquet sample loads through one pyarrow read into a memory-mapped Arrow IPC file while the tokenizer loads (`halo/data/sources/loading.py`). Each forked map worker also turns on the Rust tokenizer's own threads, with its share of two threads per usable CPU, while the parent stays serial, so no thread pool crosses a fork (`_MapWorkerCall` in `halo/data/pipeline/coordinated_map.py`). The same change moves `bfd` packing and the rejected-row filter of the other modes to numpy over Arrow columns, and maps inside `scratch_dataset_maps` skip the cache fingerprint.

The proven `ignore_merges` switch (`can_ignore_bpe_merges`) stays off on this row, because Muse Glimmer's `tokenizer.json` already sets `ignore_merges`. This commit has no Python normalizer step, and the tokenizer has no normalizer.

The token ids do not change. `encode_batch_fast` runs the same Rust model as the per-document call, and a tokenizer that overrides `_encode_plus` keeps the per-document call. The kit checks the output: its `batch_digests` check hashes the `input_ids` of every output row in order, with each row's length, on both commits. It passed on every repeat.

## Result

6,037,020.9 text-tokens/s without the change and 12,961,152.9 text-tokens/s with it, a gain of 114.69% (2.1469x). The conditions:

- reference row `muse-glimmer-30b-tokenization-cpu16`, the tokenizer of meta-models/Muse-Glimmer-30B, the kit of `base_commit` `2edfc96f`
- CPU only: 16 map workers pinned to CPUs 0-15, on a Modal container with one NVIDIA B200 and 17 CPUs
- data: the first 100,000 rows of FineWeb-Edu `sample-10BT`
- 3 interleaved repeats per side; no seed, because the stage is deterministic
- every check passed on every repeat: `inputs`, `batch_digests`, `cold_launches`, `whole_launch`

| Point | Base (text-tokens/s) | Head (text-tokens/s) | Speedup |
|---|---|---|---|
| whole sample | 6,037,020.9 | 12,961,152.9 | 2.1469 |

The Modal job requested a B200 container. Its log lines that name the GPU were not kept, so no file in the result directory shows the GPU. In the kit's own clock, the head's process tree used 0.71 CPU seconds per pinned CPU and second, and the base's 0.67, so neither side used more CPU time than its 16 CPUs give.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-tokenization-cpu16
```

The row runs on CPUs only. On the host above, one measured launch took 20.6 s on our commit and 30.1 s on the base. One run of this command from an empty scratch root and HF cache, on commit `0a429667` (this code without the thread share), took 134 s in a Modal CPU container, the download and the data build included.

## What it builds on

Nothing. All of the change is our own work on Halo's `competition` branch at `base_commit`, so `builds_on` is empty.

## Limits

Only the raw-text mode gets faster; chat mode keeps its per-row path. A tokenizer that overrides `_encode_plus` gets only the Arrow, worker and load gains. A pool of 16 threads in each worker made this row 1.247x slower than threads off in a B200 container. The share of two threads per CPU made it 1.116x faster than threads off in a Modal CPU container. We measured one tokenizer, that of meta-models/Muse-Glimmer-30B, on the kit's FineWeb-Edu sample, on one host type.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @KenWuqianghao, 2026-12-02
