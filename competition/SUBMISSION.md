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
- Branch of the public fork that holds the final code: submit/opt-hf

## What changed and why

Halo's raw-text bake (`tokenize_dataset` in text mode) encoded one document per Python call and sent every map worker a pickled tokenizer. It also gave the workers equal row counts of unequal text, and dropped rejected rows in a second pass. Now the bake encodes each Arrow batch in one `encode_batch_fast` call on the Rust backend and writes `input_ids` as int32 (`build_text_batch_processor` in `halo/data/pipeline/text_rows.py`). Forked map workers inherit the map callable, each worker gets runs of rows with equal character counts, and rejected documents never enter the output, so no filter pass runs (`coordinated_balanced_arrow_map` in `halo/data/pipeline/coordinated_map.py`). The local Parquet sample loads into a memory-mapped Arrow IPC file while the tokenizer loads: a thread decodes it in record batches while the IPC write takes them, and the load then returns the freed decode memory to the OS before the map workers fork (`_write_parquet_to_ipc` in `halo/data/sources/loading.py`). The same change moves `bfd` packing and the rejected-row filter of the other modes to numpy over Arrow columns, and maps inside `scratch_dataset_maps` skip the cache fingerprint.

Qwen3's normalizer is NFC. Python checks that a text is already in NFC, and the backend then encodes it with no normalizer (`find_python_normalizer`). `can_ignore_bpe_merges` encodes every entry of Qwen3's vocabulary, finds that each one gives its own id, and so turns on the BPE model's `ignore_merges`.

The token ids do not change. `encode_batch_fast` runs the same Rust model as the per-document call, and a tokenizer that overrides `_encode_plus` keeps the per-document call. NFC leaves a text that is already in NFC unchanged, and `ignore_merges` is on only after every vocabulary entry is shown to encode to its own id. The kit checks the output: its `batch_digests` check hashes the `input_ids` of every output row in order, with each row's length, on both commits. It passed on every repeat.

## Result

3,539,144.6 text-tokens/s without the change and 9,238,426.5 text-tokens/s with it, a gain of 161.04% (2.6104x). The conditions:

- reference row `qwen3-4b-tokenization-cpu16`, the tokenizer of Qwen/Qwen3-4B-Instruct-2507, the kit of `base_commit` `2edfc96f`
- CPU only: 16 map workers pinned to CPUs 0-15, on an HF Jobs `h200` host with one NVIDIA H200 and an Intel Xeon Platinum 8488C
- data: the first 100,000 rows of FineWeb-Edu `sample-10BT`
- 3 interleaved repeats per side; no seed, because the stage is deterministic
- every check passed on every repeat: `inputs`, `batch_digests`, `cold_launches`, `whole_launch`

| Point | Base (text-tokens/s) | Head (text-tokens/s) | Speedup |
|---|---|---|---|
| whole sample | 3,539,144.6 | 9,238,426.5 | 2.6104 |

`competition/results/qwen3-4b-tokenization-cpu16-h200/host.txt` holds the job's first log lines: the HF Jobs flavor and job ID, `nvidia-smi -L` naming the H200, the CPU model, and a check run before the kit that processes pinned to CPUs 0-15 got no more CPU time than 16 CPUs give. In the kit's own clock, the head's process tree used 0.74 CPU seconds per pinned CPU and second, and the base's 0.72, so neither side used more CPU time than its 16 CPUs give.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

The row runs on CPUs only. On the host above, one measured launch took 27.4 s on our commit and 46.2 s on the base, with the model and sample cached. From a fresh clone of `6ec0de34`, which has the same code as this branch outside `competition/`, with an empty scratch root and HF cache, `run.command` took 53.7 s on our commit, the download and the data build included, on an HF Jobs `cpu-performance` host with an AMD EPYC 7R13 and no GPU (log row RP7, job `6b1561aadccc34da94590620`). `run.minutes` is that time, rounded up to whole minutes.

## What it builds on

Nothing. All of the change is our own work on Halo's `competition` branch at `base_commit`, so `builds_on` is empty.

## Limits

Only the raw-text mode gets faster; chat mode keeps its per-row path. A tokenizer that overrides `_encode_plus` gets only the Arrow, worker and load gains. As in the Gemma 4 submission, this code leaves the Rust tokenizer's threads off in the map workers; the code of the other five tracks turns them on. We measured one tokenizer, that of Qwen/Qwen3-4B-Instruct-2507, on the kit's FineWeb-Edu sample, on one host type.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @KenWuqianghao, 2026-12-02
