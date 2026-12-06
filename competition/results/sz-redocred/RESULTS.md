# Re-DocRED paired evaluation

The training split contains 3,052 documents after lower-priority duplicate removal. The 16 relation types were chosen by retained training frequency. The test uses all 500 official documents. It asks the model to recover every directed relation in the catalog given the supplied entity mentions. [Data audit](data-audit.json)

Step 764 raised development micro F1 from 12.89% to 66.97%, ahead of step 382 at 61.65%. The fixed ARC-Challenge choice-ranking check scored 87/100 for the base and 86/100 for the selected adapter. I selected the checkpoint before loading the official test. [Selection record](selection.json) · [Training run](https://modal.com/apps/jiayou-zhong/main/ap-R4wQ1LmGR60jvDnQtoXNZY)

| Held-out measure | Base | LoRA | Change |
| --- | ---: | ---: | ---: |
| Exact triple micro F1 | 10.07% | 69.65% | +59.58 percentage points |
| Triple micro precision | 43.77% | 69.99% | +26.22 percentage points |
| Triple micro recall | 5.69% | 69.31% | +63.62 percentage points |
| Cross-sentence recall | 1.72% | 68.41% | +66.70 percentage points |
| Exact complete graphs | 5/1,500 | 17/1,500 | +12 |
| Valid outputs | 1,098/1,500 | 1,493/1,500 | +395 |
| Truncated outputs | 59/1,500 | 5/1,500 | −54 |
| Median generated tokens | 456 | 159 | −297 |
| Mean generation time per 500-document pass | 3,145.6 s | 1,104.0 s | −2,041.6 s |

The paired 95% document bootstrap interval for the F1 difference was +57.58 to +61.51 percentage points. The test used temperature 0.2, batch size 12, and a 1,536-token cap. Each of the three seeds used one H100 for both arms. The three GPUs were on one Modal node. The [paired summary](test/verified-paired.json) lists per-seed F1 and per-relation counts. The [report index](test/paired.json) points to the original reports, and [SHA-256 checksums](test/sha256.json) cover the original reports and the packaged logs. The logs had trailing whitespace stripped. [Full test job](https://modal.com/apps/jiayou-zhong/main/ap-LNUAn3AsJegBa7dbBX6xJy)

All 43 project tests passed in Halo Hopper. Ruff lint, formatting, docs links, and 185 hosted convention tests passed. A clean-checkout development replay regenerated the frozen data and matched all eight token sequences for both model arms. The pilot, replay, and test used staged model and adapter files. [Image checks](https://modal.com/apps/jiayou-zhong/main/ap-x6PJmKMcrDtNSidRIbVnTh) · [Clean-checkout replay](https://modal.com/apps/jiayou-zhong/main/ap-MrCMzkBJZANoXpZO4ZYRWV)

The task assumes numbered entity mentions and the selected relation types. Pretraining exposure to Re-DocRED is unknown. ARC checks only forced-choice ranking on one fixed sample.
