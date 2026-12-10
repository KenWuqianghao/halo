# Gemma 4 E2B receipt extraction

- Track: `ft-gemma`
- Model: `google/gemma-4-E2B-it`
- Best-use track: Modal
- Team lead: @KenWuqianghao
- Branch of the public fork: `submit/ft-gemma-cord-receipts`

## What changed

Halo attention LoRA learned to extract menu line items and receipt totals from CORD v2 images.
The image and text pipeline preserves repeated item tuples and annotated amount strings.
Training and validation exclude matches to held-out images under the overlap screen.

## Result

On one H100, item micro-F1 rose from 0.2899628252788104 to 0.5119047619047619 across three paired greedy passes.
Exact receipts rose from 27/300 to 93/300 and annotated totals from 165/285 to 237/285.
Each pass used the same 100 official test receipts. ARC-Challenge went from
76/100 to 80/100 on the fixed diagnostic. [Measurements](results/sz-gemma-cord-receipts/tables.md)

## Reproduce

Prepare the pinned public data, train with `competition/receipt_extraction/train.yaml` and
score both model arms with the documented evaluator. A private Modal Volume holds the measured
checkpoint. [Recipe and evaluation](receipt_extraction/README.md)

## Sources and limits

The source is CORD v2 under CC BY 4.0. The result covers the official Indonesian receipt corpus
under the pinned default Gemma image processor. The public model, derived dataset and writeup
are pending. [Dataset](https://huggingface.co/datasets/naver-clova-ix/cord-v2/tree/7f0115a4b758a71d6473b8d085751692da2fef98)

## What it builds on

- naver-clova-ix/cord-v2 at revision 7f0115a4b758a71d6473b8d085751692da2fef98 (Clova AI, CC BY 4.0): training, validation and test receipts
- allenai/ai2_arc ARC-Challenge at revision 210d026faf9955653af8916fad021475a3f00453: the first 100 test questions, a general diagnostic

## Acknowledgment

- Rules read and accepted by: @KenWuqianghao, 2026-12-02
- Rules read and accepted by: @Sam120204, 2026-12-05
