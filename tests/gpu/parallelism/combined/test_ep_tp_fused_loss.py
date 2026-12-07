#!/usr/bin/env python
"""EP+TP runs Liger's fused linear cross-entropy: attention-only TP leaves ``lm_head`` whole on every rank, so the
fused loss on a labelled training forward builds no logits and equals the cross-entropy of the full logits."""

import math

import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import AutoTokenizer

from halo.distributed.parallelism_config import ParallelismConfig
from halo.hardware import supports_grouped_mm
from halo.model_loading.liger.dispatch import fused_loss_applied
from halo.model_loading.parallel.loader import load_distributed_model
from tests.common.distributed import ensure_model_downloaded
from tests.common.harness import gpu_test_main
from tests.common.models import GPT_OSS_20B
from tests.common.rank_log import log

MODEL_NAME = GPT_OSS_20B
EP_SIZE = 2
TP_SIZE = 2
SEQ_LEN = 512
# The fused loss reduces each chunk's fp32 log-softmax of bf16 logits; the reference upcasts the same bf16 logits once.
LOSS_ATOL = 1e-4


@gpu_test_main(exact_world_size=TP_SIZE, prefix="ep_tp_fused_loss")
def run(ctx):
    log(f"\n{'#' * 70}\n  EP+TP fused loss (ep={EP_SIZE}, tp={TP_SIZE})\n{'#' * 70}")
    ensure_model_downloaded(MODEL_NAME, ctx.rank)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

    parallelism_config = ParallelismConfig(ep_size=EP_SIZE, tp_size=TP_SIZE, use_grouped_gemm=supports_grouped_mm())
    model, _ = load_distributed_model(
        model_name_or_path=MODEL_NAME,
        parallelism_config=parallelism_config,
        dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="flex_attention",
        use_liger_kernel=True,
    )
    model.train()

    generator = torch.Generator().manual_seed(0)
    input_ids = torch.randint(0, tokenizer.vocab_size, (1, SEQ_LEN), generator=generator).cuda()
    labels = input_ids.clone()
    # Ignored prompt rows, as train_on_completions_only leaves them.
    labels[:, : SEQ_LEN // 4] = -100

    fused = model(input_ids=input_ids, labels=labels)
    with torch.no_grad():
        hidden = model.model(input_ids=input_ids).last_hidden_state
        logits = model.lm_head(hidden).float()
        reference = F.cross_entropy(logits[0, :-1], labels[0, 1:], ignore_index=-100)

    loss = fused.loss.detach().float()
    gap = (loss - reference).abs().item()
    across_tp = loss.clone()
    dist.all_reduce(across_tp, op=dist.ReduceOp.MAX)
    log(f"  fused {loss.item():.6f}  reference {reference.item():.6f}  gap {gap:.2e}")

    checks = {
        "fused_loss_applied": fused_loss_applied(model.config),
        "no_logits_built": fused.logits is None,
        "loss_finite": math.isfinite(loss.item()),
        "loss_matches_full_logits": gap <= LOSS_ATOL,
        "loss_equal_across_tp": torch.equal(across_tp, loss),
    }
    return {"checks": checks}


if __name__ == "__main__":
    run()
