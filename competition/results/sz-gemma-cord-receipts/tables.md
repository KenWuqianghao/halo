# Gemma 4 E2B receipt extraction results

The base and adapter produced identical predictions across their three greedy repetitions. Each pass used the same 100 official CORD v2 test receipts on one Modal H100. I rescored all six prediction files.

| Metric per pass | Base | Halo LoRA |
| --- | ---: | ---: |
| Exact receipts | 9/100 | 31/100 |
| Schema-valid responses | 71/100 | 99/100 |
| Annotated receipt totals | 55/95 | 79/95 |
| Missing totals returned as null | 0/5 | 0/5 |
| Matched item tuples | 78/251 | 129/251 |
| Predicted item tuples | 287 | 253 |
| Item micro-F1 | 0.289963 | 0.511905 |
| ARC-Challenge at seed 42 | 76/100 | 80/100 |

On the 71 test receipts where base output already conformed to the schema, item micro-F1 rose from 0.342105 to 0.486322 and exact receipts from 9 to 25. The validation job used 48 other receipts. It went from 5 to 18 exact receipts and from 21/47 to 43/47 annotated totals. Halo SFT trained for 63 steps on 501 selected training receipts. [Validation run](https://modal.com/apps/jiayou-zhong/main/ap-nrxL2Dl3To9slQua6M86zy) · [Held-out run](https://modal.com/apps/jiayou-zhong/main/ap-CnsQOOVRuzgdoIRC3eWQAt)

## Checks and limits

The overlap screening rejected 19 training and one validation match across official splits. The selected splits share no exact image digest. The CPU audit checked the image processor, completion mask and training sequence lengths. Its first attempt omitted the model generation terminators and failed before collation. The corrected audit passed. [Dataset preparation](https://modal.com/apps/jiayou-zhong/main/ap-OgzxP95LOk4hKR6pAWNcbV) · [CPU audit](https://modal.com/apps/jiayou-zhong/main/ap-onEqUqbDa3sOZcOla49WOY)

Both model arms reproduced their eight saved validation outputs on clean candidate and official-base Halo archives. The held-out job compared both models against the same team checkout. Ruff, three focused tests, and 185 CI conventions passed. The broader suite reproduced the team base's 24 failures and 19 setup errors by test ID. [Clean replay](https://modal.com/apps/jiayou-zhong/main/ap-sx7di7cRje6gtdhqbtPbnl) · [Image checks](https://modal.com/apps/jiayou-zhong/main/ap-qeNCZCBOFZvO3iKx470DIj)

The score preserves the annotated currency marks, separators and item multiplicity. This result covers Indonesian receipts from CORD v2 under the pinned Gemma processor configuration. The public adapter, derived dataset and writeup are pending.
