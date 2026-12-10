# GoEmotions tagging with Qwen3 0.6B

Macro-F1 on the 5,427 official GoEmotions test comments rose from 0.11071142054807184 to 0.37932281086154623 over three paired H100 passes. Micro-F1 rose from 0.1665982391314265 to 0.5466520307354555. Mean exact label sets rose from 24 to 2,678. On ARC-Challenge the strict bare-label score rose from 0/100 to 39/100. Forced-choice accuracy on a separate sample fell from 53/100 to 50/100. [Held-out job](https://modal.com/apps/jiayou-zhong/main/ap-n7oaxJahQxytos1YWE7GYj)

The `ft-hf` candidate uses `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca`. Halo trained a rank-16 attention adapter on 4,096 comments after cross-split overlap checks. The same evaluator scores all 28 labels in both arms. Inference was greedy, and the three passes share one training seed and one test set. [Pinned dataset](https://huggingface.co/datasets/google-research-datasets/go_emotions/tree/add492243ff905527e67aeb8b80c082af02207c3)

The [reproduction guide](goemotions/README.md) describes the pinned data, training and comparison. The [evidence table](results/sz-qwen-goemotions/tables.md) records every pass and all per-label results. The intended public branch is `submit/ft-hf-goemotions`. Public artifacts are pending.

## What it builds on

- google-research-datasets/go_emotions (simplified) at revision add492243ff905527e67aeb8b80c082af02207c3: train, validation and test comments
- allenai/ai2_arc ARC-Challenge at revision 210d026faf9955653af8916fad021475a3f00453: the first 100 test questions, a general diagnostic

## Acknowledgment

- Rules read and accepted by: @KenWuqianghao, 2026-12-02
- Rules read and accepted by: @Sam120204, 2026-12-05
