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

Halo's raw-text bake (`tokenize_dataset` in text mode) encoded one document per Python call and sent every map worker a pickled tokenizer. It also gave the workers equal row counts of unequal text, and dropped rejected rows in a second pass. Now the bake encodes each Arrow batch in one `encode_batch_fast` call on the Rust backend and writes `input_ids` as int32 (`build_text_batch_processor` in `halo/data/pipeline/text_rows.py`). Forked map workers inherit the map callable, each worker gets runs of rows with equal character counts, and rejected documents never enter the output, so no filter pass runs (`coordinated_balanced_arrow_map` in `halo/data/pipeline/coordinated_map.py`). The local Parquet sample loads through one pyarrow read into a memory-mapped Arrow IPC file while the tokenizer loads (`halo/data/sources/loading.py`). Each forked map worker also turns on the Rust tokenizer's own threads, with its share of two threads per usable CPU, while the parent stays serial, so no thread pool crosses a fork (`_MapWorkerCall` in `halo/data/pipeline/coordinated_map.py`). The same change moves `bfd` packing and the rejected-row filter of the other modes to numpy over Arrow columns, and maps inside `scratch_dataset_maps` skip the cache fingerprint.

gpt-oss's tokenizer has no normalizer and its `tokenizer.json` already sets `ignore_merges`, so neither tokenizer-specific step of the code engages on this row: the Python normalizer (`find_python_normalizer`) and the proven `ignore_merges` switch (`can_ignore_bpe_merges`).

The token ids do not change. `encode_batch_fast` runs the same Rust model as the per-document call, and a tokenizer that overrides `_encode_plus` keeps the per-document call. The kit checks the output: its `batch_digests` check hashes the `input_ids` of every output row in order, with each row's length, on both commits. It passed on every repeat.

## Result

6,372,842.1 text-tokens/s without the change and 13,510,823.4 text-tokens/s with it, a gain of 112.01% (2.1201x). The conditions:

- reference row `gpt-oss-20b-tokenization-cpu16`, the tokenizer of openai/gpt-oss-20b, the kit of `base_commit` `2edfc96f`
- CPU only: 16 map workers pinned to CPUs 0-15, on a Modal container with one NVIDIA B200 and a hard limit of 16 CPUs (`cpu=(16, 16)`)
- data: the first 100,000 rows of FineWeb-Edu `sample-10BT`
- 3 interleaved repeats per side; no seed, because the stage is deterministic
- every check passed on every repeat: `inputs`, `batch_digests`, `cold_launches`, `whole_launch`

| Point | Base (text-tokens/s) | Head (text-tokens/s) | Speedup |
|---|---|---|---|
| whole sample | 6,372,842.1 | 13,510,823.4 | 2.1201 |

`competition/results/gpt-oss-20b-tokenization-cpu16-b200/host.txt` holds the job's first log lines: 16 CPUs from `nproc` and from the CPU affinity, and `nvidia-smi -L` naming the NVIDIA B200. In the kit's own clock, the head's process tree used 0.71 CPU seconds per pinned CPU and second, and the base's 0.69, so neither side used more CPU time than its 16 CPUs give.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-tokenization-cpu16
```

The row runs on CPUs only. On the host above, one measured launch took 20.3 s on our commit and 28.6 s on the base, with the model and sample cached. `run.minutes` comes from those launches; a run from an empty HF cache was not timed on this host.

## What it builds on

Nothing. All of the change is our own work on Halo's `competition` branch at `base_commit`, so `builds_on` is empty.

## Limits

Only the raw-text mode gets faster; chat mode keeps its per-row path. A tokenizer that overrides `_encode_plus` gets only the Arrow, worker and load gains. The thread share was tuned at 16 workers on 16 CPUs; other worker counts were not measured. We measured one tokenizer, that of openai/gpt-oss-20b, on the kit's FineWeb-Edu sample, on one host type.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @KenWuqianghao, 2026-12-02
