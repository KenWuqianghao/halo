# Inkling 2 Mini log template results

The base and adapter produced identical predictions across their three greedy repetitions. Each pass used the same 192 messages from four held-out projects on one Modal H200.

| Metric per pass | Base | Halo LoRA |
| --- | ---: | ---: |
| Exact templates | 79/192 | 152/192 |
| Messages with runtime values | 64/145 | 106/145 |
| Fixed messages | 15/47 | 46/47 |
| Dask Distributed | 23/55 | 45/55 |
| FastAPI | 13/26 | 25/26 |
| Python LSP Server | 26/55 | 45/55 |
| Scrapy | 17/56 | 37/56 |
| Character-span micro F1 | 0.507592 | 0.790244 |
| ARC-Challenge at seed 42 | 92/100 | 93/100 |

Regex masking recovered 55/192 exact templates. Botocore and Django development results improved from 55/96 to 79/96. The development job trained on 768 separate rows for 48 optimizer steps. The held-out job started from that frozen checkpoint. I downloaded and rescored all six test prediction files. [Development job](https://modal.com/apps/jiayou-zhong/main/ap-pWpH0fMBBuRLG7DGYmZZkQ) · [Held-out job](https://modal.com/apps/jiayou-zhong/main/ap-HfvClRtpOy6dytCahgykc3)

## Checks and limits

The builder rejects empty local source checkouts. A fresh download of the pinned repos regenerated all three measured files byte for byte. The test used 183 distinct source templates. Repository, exact-message, and normalized near-template audits found no overlap across the splits.

Both model arms matched all eight saved development outputs when the evaluator ran on a clean candidate archive. On the official Halo base, the adapter matched all eight and the untuned model produced two different outputs. The sample's exact counts were 5 to 7 on the official checkout and 4 to 7 on the candidate checkout. The first replay stopped at the strict cross-checkout equality assertion. The completed replay recorded the difference and finished all four comparisons. [First replay](https://modal.com/apps/jiayou-zhong/main/ap-THAYXDYvlkFgjigQRryMl8) · [Completed replay](https://modal.com/apps/jiayou-zhong/main/ap-h8Xcco3kIYsVc83kmVRLTv)

All five project tests passed in the public Halo image. Ruff and the 185 CI convention tests passed. The broader convention suite reproduced the team base's 24 failures and 19 setup errors by test ID. [CI checks](https://modal.com/apps/jiayou-zhong/main/ap-7k2z2MiGgqOEdL4EZjttWM) · [Broad suite](https://modal.com/apps/jiayou-zhong/main/ap-ulx1gMWSFhBBcpdmZY0x2f)

The task uses single-line messages derived from public Python sources with synthetic runtime values. The renderer approximates formatting precision and widths. This evaluation covers canonical masking on those examples. Live runtime logs and grouping remain unmeasured.
