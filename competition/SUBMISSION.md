# Bilingual newspaper OCR correction

On each of three H100 passes over the 716 official An Gaodhal test lines, Halo LoRA reduced the character error rate from 0.06160064672594988 to 0.02833468067906225. Raw OCR had a character error rate of 0.029749393694421988. Exact lines rose from 350/716 for the base and 436/716 for raw OCR to 479/716 for the adapter.

The `ft-nemotron` experiment uses `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` at `dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f`. I trained the adapter with Halo on 5,991 overlap-filtered training lines. The model can copy an unchanged line. It still edited 24 of 436 already-correct lines. The first 100 ARC-Challenge questions scored 83/100 for the base and 80/100 for the adapter.

The [reproduction guide](newspaper_ocr/README.md) gives the pinned data, training command, and paired runner. The [evidence](results/sz-nemotron-newspaper/tables.md) covers all three passes. An Gaodhal provides short lines from one historic newspaper, with no source page IDs in this release. The intended public-fork branch is `submit/ft-nemotron-newspaper-ocr`. The clean-base reproduction check and public artifacts are pending. [Paired run](https://modal.com/apps/jiayou-zhong/main/ap-zEZlszpg22pyAgXK6Zewfe) · [Dataset attribution](https://aclanthology.org/2024.lt4hala-1.9/)

## What it builds on

- ancatmara/an-gaodhal-ocr-correction at revision db839248875fd87c5a533ccb4e9f9d6cfd8ca2a6 (CC BY-SA 4.0): train and test lines
- allenai/ai2_arc ARC-Challenge at revision 210d026faf9955653af8916fad021475a3f00453: the first 100 test questions, a general diagnostic

## Acknowledgment

- Rules read and accepted by: @KenWuqianghao, 2026-12-02
- Rules read and accepted by: @Sam120204, 2026-12-05
