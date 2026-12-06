# Muse Glimmer chessboard piece placement

On the 128 held-out chessboards, exact piece placement improved from 21.09% to 51.56%. The same boards were evaluated for each seed. Muse Glimmer 30B at revision 1297fd7dfeac4598948a5d15886968435c81c2b7, BF16 on one B200 per worker, batch size 4, greedy, low reasoning effort, 3072 generated tokens max, paired frozen step-160 adapter, four independent shards per seed on the same 128 boards, seeds 42, 43 and 44.

| Seed | Base exact | Step 160 exact | Corrected | New errors |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 27/128 | 66/128 | 52 | 13 |
| 43 | 27/128 | 66/128 | 52 | 13 |
| 44 | 27/128 | 66/128 | 52 | 13 |

| Held-out metric across three passes | Base | Step 160 | Change in percentage points |
| --- | ---: | ---: | ---: |
| Valid piece placement | 318/384 | 342/384 | +6.25 |
| Exact board | 81/384 | 198/384 | +30.47 |
| Correct squares | 16,515/24,576 | 21,528/24,576 | +20.40 |
| Correct occupied squares | 3,462/7,296 | 6,120/7,296 | +36.43 |
| Correct empty squares | 13,053/17,280 | 15,408/17,280 | +13.63 |
| Exact board, familiar art | 21/192 | 126/192 | +54.69 |
| Exact board, unseen Fantasy art | 60/192 | 72/192 | +6.25 |
| Exact board, Black orientation | 12/192 | 81/192 | +35.94 |
| Exact board, White orientation | 69/192 | 117/192 | +25.00 |

Seed 42's paired board bootstrap interval was +19.53 to +41.41 percentage points. The statistic resamples boards from one pass. Median generated tokens by seed were 1515.0, 1515.0, 1515.0 for base and 41.0, 41.0, 41.0 for the adapter. The base exhausted its cap on 5, 5, 5 boards and the adapter on 0, 0, 0 boards.

The fixed ARC-Challenge diagnostic moved from 61/64 to 62/64. Step 160 was frozen on development before any held-out generation. The four-board replay agreed with the archived base and adapter generations on 4/4 and 4/4 boards from the official-base tree and 4/4 and 4/4 boards from the candidate tree, respectively. A full sequential replay from those two trees remains unverified. The test covers synthetic diagrams and one unseen piece style. The fixed ARC subset is a single text diagnostic.

[Seed 42](https://modal.com/apps/jiayou-zhong/main/ap-NOAiihx2kozDDq92DmwxPp) · [Seed 43](https://modal.com/apps/jiayou-zhong/main/ap-y16RfofDDM318nXF61Eatw) · [Seed 44](https://modal.com/apps/jiayou-zhong/main/ap-1GVVVVoAcoi6RMUmpcu551) · [Clean replay](https://modal.com/apps/jiayou-zhong/main/ap-hdR7jImE8F4c7dfkJSBwRf)

The decoded predictions match across seeds for both arms. Run the archived scorer with the separately staged test manifest to verify the packet.

```bash
PYTHONPATH="$PWD" python competition/results/sz-muse-chess/collect_test.py \
  --data "$HALO_EVAL_DATA/test.jsonl" --run heldout-v1 --seed 42
```
