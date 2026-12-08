# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @KenWuqianghao
- Branch of the public fork that holds the final code: submit/opt-inkling-step

## What changed and why

An Inkling-2-Mini LoRA SFT step ran its attention residuals, message gates, short convolutions and expert combine as eager elementwise chains, its full-attention layers under a score_mod over every key, and its head over a full logits plane. Nine changes shorten the step and lower its peak memory:

- The block and message attention residuals and the message gate blend run as Triton kernels (halo/kernels/inkling2_residuals.py).
- The softcapped SwiGLU expert combine runs on Halo's fused GLU kernel, packed in place (softcapped_swiglu in halo/kernels/fused_glu.py).
- A full-attention layer attends the keys past the relative extent in a second FlexAttention call with no score_mod, merged by the normalizers, so the relative-bias gradient covers only the band.
- A batch runs in one FlexAttention call under a batched block mask, in place of one call per row.
- The short convolutions (static and dynamic taps), the q/k L2 clips, the unweighted RMS norm and the output gate run as Triton kernels.
- The head runs Liger's fused linear cross-entropy with the final-logit softcap and the vocabulary cut inside the kernel, in 1,024-row chunks, so no full logits plane exists.
- The message gate's two fp32 RMS norms, their casts and their concat run as one kernel each way (fused_gate_norm_concat in halo/kernels/inkling2_residuals.py).
- The relative logits are emitted contiguous from heads-first relative states, so the gradient of the [batch, heads, q_len, rel_extent] logits needs no copy.
- Each PEFT LoRA linear over a plain nn.Linear runs as one autograd node that returns PEFT's output and gradients bit for bit (apply_fused_lora_linear in halo/models/lora_linear.py).

halo/models/families/inkling2.py applies the family changes and the load warms every kernel. The rows, the token ids and the loss formula do not change.

## Result

The geometric mean throughput rose from 2,447.1 to 4,571.0 tokens/s/GPU (+86.79%) on one H200. Halo measured three repeats per side on the nine shapes that both trees fit. The reference kit passed its data, batch and loss checks. The candidate also fit 32k tokens at 105.7 GiB.

| Point | Base (tokens/s/GPU) | Ours (tokens/s/GPU) |
|---|---|---|
| seq 1k, batch 1 | 1,155.0 | 1,527.0 |
| seq 1k, largest batch that fits (16) | 2,708.7 | 6,690.5 |
| seq 2k, batch 1 | 2,232.9 | 2,882.7 |
| seq 2k, largest batch that fits (8) | 2,866.7 | 6,245.5 |
| seq 4k, batch 1 | 2,679.0 | 4,934.4 |
| seq 4k, largest batch that fits (5) | 2,901.1 | 5,970.4 |
| seq 8k, batch 1 | 2,743.7 | 5,383.6 |
| seq 8k, largest batch that fits (2) | 2,816.0 | 5,621.4 |
| seq 16k, batch 1 | 2,617.1 | 5,312.4 |
| seq 16k, largest batch that fits (1) | 2,617.1 | 5,312.4 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 16384x1
```

It needs one H200. The clean-checkout run took 304 seconds on the base and 189 seconds on the candidate. Run it in a checkout of `base_commit` and in this one, each with its own `--root`: both print the same `batch_digests_sha256`. The whole grid, base and head with 3 repeats:

```bash
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base 2edfc96f20515d17341b90bbee25ac3186076df2 --repeats 3
```

## What it builds on

- Microck/halo commit b44d1340 and Rooster-Cogburn77/halo commit 25747e5a: the idea of one FlexAttention call per batch. The change here is new code.
- billy-enrizky/halo commit 2973bc6c, sean-regents/halo commit df1f0864 and Rooster-Cogburn77/halo commit 25747e5a: the fused linear cross-entropy for Inkling 2 with the softcap in the kernel. Implemented again on Halo's Liger family roles.
- Rooster-Cogburn77/halo commit fec27f0e, Microck/halo commit 0c22e729 and Droptops/halo, branch opt-inkling: the idea of a fused kernel for the message gate norms. The kernel here is new code.
- mr-jones123/halo, branch work: the same reorder of the relative logits. The change here is new code.
- Droptops/halo, branch opt-meta, commit 0070e155: the idea of one fused autograd node for a LoRA linear (their _MuseLoraLinearFn, for Muse Glimmer at dropout 0). The implementation here is new, for every PEFT LoRA linear, and returns PEFT's bits. No code copied.

The other changes are new work on top of Halo's `competition` branch at `base_commit`.

## Limits

The family kernels run on CUDA only. Measured on one GPU with LoRA; the EP4 row of Inkling-2-Small is not measured. Change 7 differs from the eager chain by one ulp on about 3e-6 of the bf16 elements. Change 8 changes the gradient of the relative profile bank, which a LoRA run freezes, on 0.4% of its elements. Change 9 was not measured alone on this row. The base ran out of memory at 32k tokens on H200, so the kit leaves that point out of the throughput ratio. At seq 1k batch 1 the step is host-bound and the gain is smaller.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @KenWuqianghao, 2026-12-02
- Rules read and accepted by: @Sam120204, 2026-12-05
