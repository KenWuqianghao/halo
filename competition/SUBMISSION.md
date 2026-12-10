# Muse Glimmer chessboard piece placement

Track `ft-meta`. Model `meta-models/Muse-Glimmer-30B`.

Train an attention LoRA with Halo to transcribe the piece-placement field of FEN from a chessboard image. Images use pinned Lichess positions and licensed piece artwork. The unseen test style was kept out of training and development.

On the 128 held-out chessboards, exact piece placement improved from 0.2109375 to 0.515625. The same boards were evaluated for each seed. The model learned more on familiar styles than on unseen Fantasy pieces. The test covers synthetic diagrams and one unseen piece style. The fixed ARC subset is a single text diagnostic.

## Reproduce

Provide the staged image dataset and checkpoint, then run on one B200 in the public Halo Blackwell image. Set `HALO_EVAL_SEED` to 42, 43 and 44 for the three passes.

```bash
PYTHONPATH="$PWD:${HALO_EVAL_ROOT:-$PWD}" python -m competition.muse_chess.evaluate --data "$HALO_EVAL_DATA/test.jsonl" --split test --output "$HALO_EVAL_OUT" --batch-size 4 --max-new-tokens 3072 --seed "${HALO_EVAL_SEED:-42}" ${HALO_ADAPTER:+--adapter "$HALO_ADAPTER"}
```

The four-board replay agreed with the archived base and adapter generations on 4/4 and 4/4 boards from the official-base tree and 4/4 and 4/4 boards from the candidate tree, respectively. A full sequential replay from those two trees remains unverified.

The branch of the public fork is `submit/ft-meta-chess-boards`. The public artifact links are pending.

The [dataset audit](results/sz-muse-chess/data-v1/audit.json) records the Lichess position and artwork sources.

## What it builds on

- meta-models/Muse-Glimmer-30B at revision 1297fd7dfeac4598948a5d15886968435c81c2b7, the base model
- Lichess/chess-puzzles at revision 461725966ea46898ec6481372a6326de3281bfbd (CC0): positions from train-00000-of-00003.parquet
- lichess-org/lila at commit 63d3e5025b18497003f2590959d7f00e48ebbd89: the Celtic, Chessnut, Fantasy and RhosGFX piece sets, under the licenses in competition/muse_chess/prepare.py (LexLuengas/chessnut-pieces 2b8eaf14, maurimo/chess-art 18baed27)
- allenai/ai2_arc ARC-Challenge: a 64-question general diagnostic; its revision is not recorded on this branch

## Acknowledgment

- Rules read and accepted by @KenWuqianghao on 2026-12-02.
- Rules read and accepted by @Sam120204 on 2026-12-05.
