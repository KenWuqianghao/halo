#!/usr/bin/env python
"""The family kernels of a TP shard run on its share of the heads, at TP=2 through the loader.

A tiny Muse Glimmer runs every query and key head through ``head_norm_rotary_embed``, one key head a rank, and its
loss and every gradient equal those of the same model on the unfused norm and rotary, bit for bit. A tiny Qwen3 with
Liger's norms and RoPE runs ``rms_norm_rotary`` on its rank's heads and compiles nothing after the load's warm-up.

Run: torchrun --nproc_per_node=2 tests/gpu/parallelism/tp/test_tp_family_kernels.py
"""

from unittest import mock

import torch
from torch.distributed.tensor import DTensor
from transformers import AutoTokenizer

from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels import rms_norm_rotary, rotary
from halo.model_loading.parallel.loader import load_distributed_model
from halo.models.families import muse_glimmer, qwen3
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import QWEN3_0_6B
from tests.common.tiny_models import TINY_DENSE_FAMILIES, shared_tiny_family_checkpoint

SEED = 42
TP_SIZE = 2
_LIGER_NORMS_AND_ROPE = {"rope": True, "rms_norm": True, "swiglu": False, "cross_entropy": False}


def _load(ctx, family_name: str, **load):
    family = TINY_DENSE_FAMILIES[family_name]
    tokenizer = AutoTokenizer.from_pretrained(QWEN3_0_6B)
    checkpoint = shared_tiny_family_checkpoint(ctx, family, f"tp_kernels_{family_name}", tokenizer, SEED)
    model, _ = load_distributed_model(
        checkpoint,
        ParallelismConfig(tp_size=TP_SIZE),
        torch.bfloat16,
        model_class=family.load_class,
        trust_remote_code=family.trust_remote_code,
        attn_implementation="eager",
        **load,
    )
    return model.train()


def _loss_and_gradients(model, input_ids) -> list[torch.Tensor]:
    """This rank's loss and the local shard of every gradient."""
    model.zero_grad(set_to_none=True)
    loss = model(input_ids=input_ids, labels=input_ids, use_cache=False).loss
    loss.backward()
    grads = (p.grad for p in model.parameters() if p.grad is not None)
    return [loss.detach(), *((g.to_local() if isinstance(g, DTensor) else g).clone() for g in grads)]


def _input_ids(model) -> torch.Tensor:
    vocab = model.config.get_text_config().vocab_size
    return torch.randint(4, vocab, (2, 64), generator=torch.Generator().manual_seed(SEED)).cuda()


def _binaries(*kernels) -> int:
    return sum(len(kernel.device_caches[torch.cuda.current_device()][0]) for kernel in kernels)


def test_muse_glimmer_runs_the_head_kernel_on_each_ranks_heads(ctx):
    model = _load(ctx, "muse_glimmer", use_liger_kernel=False)
    input_ids = _input_ids(model)
    text = model.config.get_text_config()
    kernels = (rotary._head_norm_rotary_fwd_kernel, rotary._head_norm_rotary_bwd_kernel)
    warm = _binaries(*kernels)
    with mock.patch.object(muse_glimmer, "head_norm_rotary_embed", wraps=rotary.head_norm_rotary_embed) as kernel:
        ours = _loss_and_gradients(model, input_ids)
    heads = sorted({call.args[0].shape[2] for call in kernel.call_args_list})
    assert kernel.call_count == 2 * text.num_hidden_layers, f"{kernel.call_count} head kernel calls"
    assert heads == sorted({text.num_attention_heads // TP_SIZE, text.num_key_value_heads // TP_SIZE}), heads
    assert _binaries(*kernels) == warm, "the head kernel compiled after the warm-up"
    with mock.patch.object(muse_glimmer, "_runs_head_kernel", return_value=False):
        theirs = _loss_and_gradients(model, input_ids)
        again = _loss_and_gradients(model, input_ids)
    assert len(ours) == len(theirs) > 1 and torch.isfinite(theirs[0])
    assert all(torch.equal(a, b) for a, b in zip(theirs, again, strict=True)), "the reference does not repeat"
    differing = [index for index, (a, b) in enumerate(zip(ours, theirs, strict=True)) if not torch.equal(a, b)]
    assert not differing, f"tensors {differing} differ from the unfused path"


def test_qwen3_runs_the_q_k_kernel_on_each_ranks_heads_with_nothing_compiled_after_the_load(ctx):
    model = _load(ctx, "qwen3", use_liger_kernel=True, liger_kernel_config=_LIGER_NORMS_AND_ROPE)
    kernels = (rms_norm_rotary._rms_norm_rotary_fwd_kernel, rms_norm_rotary._rms_norm_rotary_bwd_kernel)
    warm = _binaries(*kernels)
    with mock.patch.object(qwen3, "rms_norm_rotary", wraps=rms_norm_rotary.rms_norm_rotary) as kernel:
        _loss_and_gradients(model, _input_ids(model))
    config = model.config
    assert kernel.call_count == config.num_hidden_layers, f"{kernel.call_count} q/k kernel calls"
    q, k = kernel.call_args.args[0], kernel.call_args.args[3]
    assert (q.shape[2], k.shape[2]) == (config.num_attention_heads // TP_SIZE, config.num_key_value_heads // TP_SIZE)
    assert _binaries(*kernels) == warm, f"{_binaries(*kernels) - warm} q/k binaries compiled after the load"


@gpu_test_main(exact_world_size=TP_SIZE, prefix="tp_family_kernels")
def run(ctx) -> dict:
    torch.cuda.set_device(ctx.device)
    checks: dict[str, bool] = {}
    record_check(
        checks,
        "muse_glimmer_head_kernel_bits",
        lambda: test_muse_glimmer_runs_the_head_kernel_on_each_ranks_heads(ctx),
    )
    record_check(
        checks,
        "qwen3_qk_kernel_warm",
        lambda: test_qwen3_runs_the_q_k_kernel_on_each_ranks_heads_with_nothing_compiled_after_the_load(ctx),
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
