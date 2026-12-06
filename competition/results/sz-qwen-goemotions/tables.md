# GoEmotions results

Each pass compared the pinned Qwen/Qwen3-0.6B base and frozen Halo LoRA adapter on one H100 in Halo Hopper 1.3.0. The batch size was 64 with greedy decoding. [Development job](https://modal.com/apps/jiayou-zhong/main/ap-cuQCU720awsdA0chgbgc7e) · [Official test job](https://modal.com/apps/jiayou-zhong/main/ap-n7oaxJahQxytos1YWE7GYj)

| Model | Seed | Macro-F1 | Micro-F1 | Exact sets | Valid JSON label arrays |
|---|---:|---:|---:|---:|---:|
| base | 42 | 0.110711 | 0.166598 | 24/5,427 | 4,634/5,427 |
| adapter | 42 | 0.379323 | 0.546652 | 2,678/5,427 | 5,427/5,427 |
| base | 43 | 0.110711 | 0.166598 | 24/5,427 | 4,634/5,427 |
| adapter | 43 | 0.379323 | 0.546652 | 2,678/5,427 | 5,427/5,427 |
| base | 44 | 0.110711 | 0.166598 | 24/5,427 | 4,634/5,427 |
| adapter | 44 | 0.379323 | 0.546652 | 2,678/5,427 | 5,427/5,427 |
| Always neutral | — | 0.017694 | 0.304015 | 1,606/5,427 | 5,427/5,427 |

On ARC-Challenge at seed 42 the base got 0/100 and the adapter got 39/100. A replay retained the responses and reproduced both counts. The base gave 0/100 bare choice labels and the adapter gave 81/100. On the next 100 questions, selecting the highest-likelihood answer label scored 53/100 for base and 50/100 for adapter. That comparison does not use free text. [ARC audit](https://modal.com/apps/jiayou-zhong/main/ap-2JNiYL9FcPvc08xAMBFLqR)

## Test scores by label

| Label | Official test examples | Base F1 | Adapter F1 | Change |
|---|---:|---:|---:|---:|
| admiration | 504 | 0.311833 | 0.614173 | +0.302340 |
| amusement | 264 | 0.205258 | 0.752727 | +0.547469 |
| anger | 198 | 0.132743 | 0.359882 | +0.227139 |
| annoyance | 320 | 0.000000 | 0.260692 | +0.260692 |
| approval | 351 | 0.202830 | 0.323353 | +0.120523 |
| caring | 135 | 0.013072 | 0.130719 | +0.117647 |
| confusion | 153 | 0.179894 | 0.341270 | +0.161376 |
| curiosity | 284 | 0.060606 | 0.430830 | +0.370224 |
| desire | 83 | 0.000000 | 0.235294 | +0.235294 |
| disappointment | 151 | 0.072590 | 0.161435 | +0.088845 |
| disapproval | 267 | 0.185584 | 0.256927 | +0.071343 |
| disgust | 123 | 0.029851 | 0.342541 | +0.312691 |
| embarrassment | 37 | 0.088889 | 0.227273 | +0.138384 |
| excitement | 103 | 0.054361 | 0.410256 | +0.355895 |
| fear | 78 | 0.098160 | 0.508475 | +0.410315 |
| gratitude | 352 | 0.209059 | 0.886003 | +0.676944 |
| grief | 6 | 0.000000 | 0.000000 | +0.000000 |
| joy | 161 | 0.061404 | 0.500000 | +0.438596 |
| love | 238 | 0.235294 | 0.746137 | +0.510843 |
| nervousness | 23 | 0.022069 | 0.200000 | +0.177931 |
| optimism | 186 | 0.133333 | 0.459259 | +0.325926 |
| pride | 16 | 0.105263 | 0.315789 | +0.210526 |
| realization | 145 | 0.027211 | 0.089744 | +0.062533 |
| relief | 11 | 0.000000 | 0.000000 | +0.000000 |
| remorse | 56 | 0.000000 | 0.607143 | +0.607143 |
| sadness | 156 | 0.263959 | 0.460938 | +0.196978 |
| surprise | 141 | 0.080874 | 0.344086 | +0.263212 |
| neutral | 1,787 | 0.325782 | 0.656092 | +0.330310 |

The three passes share one trained seed and one evaluation corpus. They check replay consistency. The scores measure agreement with GoEmotions labels for Reddit comments. They do not estimate performance in a different domain. Foundation-model pretraining exposure is unknown.

## Verification

I re-scored both development response files and all six test files against the frozen JSONL. The prediction IDs, reference hashes, parsed labels and summary metrics matched the receipts. The test receipt verifies the SHA-256 of the frozen adapter and data.

I ran Ruff lint, format checks, 34 project tests and the repository convention tests in the public Halo image. The 23 failures and 19 errors in the broader suite reproduced on integration base `2d89391f`. They concern the sandbox network port range and `/proc/self/clear_refs`. [Check job](https://modal.com/apps/jiayou-zhong/main/ap-dWFtII1TE6QSztbCjRzKx0) · [Base recheck](https://modal.com/apps/jiayou-zhong/main/ap-tMVI9tAvDYWIhnkJpychXz)

The clean-tree job ran the same evaluator on archived base and candidate Halo sources, with the competition evaluator supplied to both. It compared 64 development examples per arm with the original pilot. [Replay job](https://modal.com/apps/jiayou-zhong/main/ap-hFbG1Ff308oszpBJ6TeuKk)
- base / base: 0 of 64 raw responses differed.
- base / adapter: 0 of 64 raw responses differed.
- candidate / base: 0 of 64 raw responses differed.
- candidate / adapter: 0 of 64 raw responses differed.

The full replay rebuilt all split hashes from pinned public Parquet files on both clean trees and repeated seed 42 on all 5,427 test rows. The competition evaluator was supplied to both trees. Each tree started with an empty model cache. The adapter arm reused the base model cache and read the frozen local checkpoint from the private Volume. [Full replay](https://modal.com/apps/jiayou-zhong/main/ap-XxSazh88PzGf0NEpzuOj1v)
