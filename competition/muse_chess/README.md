# Chessboard piece placement with Muse Glimmer 30B

The model reads a rendered chessboard and returns the piece-placement field of FEN in canonical order. The scorer compares all 64 squares. It reports the rate of valid responses, exact boards, correct pieces on occupied squares and correct empty squares, with breakdowns by orientation and piece style.

The position source is the first Parquet shard of the pinned CC0 Lichess Chess Puzzles snapshot. The preparation script records artwork revisions, licenses and file hashes in the dataset audit. Training includes Chessnut and RhosGFX. Celtic is held out until development and Fantasy until test. Source positions are deduplicated across splits, including a check after rotating boards by 180 degrees. Both orientations appear in each style group. [Position source](https://huggingface.co/datasets/Lichess/chess-puzzles/tree/461725966ea46898ec6481372a6326de3281bfbd) · [Artwork credits](https://github.com/lichess-org/lila/blob/63d3e5025b18497003f2590959d7f00e48ebbd89/COPYING.md)

Prepare the images and manifests from a local copy of the pinned shard. The command checks the shard digest before selecting examples.

```bash
uv run --no-project --python 3.12 \
  --with numpy==1.26.4 --with Pillow==10.4.0 --with pyarrow==17.0.0 --with resvg-py==0.2.6 \
  python -m competition.muse_chess.prepare --shard "$scratch/train-00000-of-00003.parquet" \
  --output "$scratch/chess"
```

Train and score on one B200 in the public Halo Blackwell image. The recipe saves the step-80 and step-160 attention LoRA adapters. Use the development split to choose the adapter before opening the test split.

```bash
python -m competition.muse_chess.train --data "$scratch/chess/train.jsonl" --output "$scratch/train"
python -m competition.muse_chess.evaluate --data "$scratch/chess/dev.jsonl" --split dev \
  --adapter "$scratch/train/checkpoint/checkpoint-80" --output "$scratch/dev-80"
python -m competition.muse_chess.score --data "$scratch/chess/dev.jsonl" \
  --predictions "$scratch/dev-80/adapter.jsonl" --base "$scratch/dev-80/base.jsonl" \
  --output "$scratch/dev-80-metrics.json"
```
