#!/usr/bin/env python
"""Halo's q/k RMSNorm and rotary kernel against Liger's three launches (RMSNorm on the queries, RMSNorm on the keys,
RoPE on the pair) in bf16. Outputs carry the bits of Liger's row kernels at every size. Against the kernels Liger picks
by itself, outputs and gradients are bit-identical under the row count where it changes kernel and a few elements per
million sit a rounding step away above it. A dense Qwen3 with Liger applied gives the same loss and gradients through
the patched attention as through upstream's, with a cache too, and an fp32 model or queries at the size limit keep Liger's launches."""

from unittest import mock

import torch
from liger_kernel.transformers.rms_norm import LigerRMSNorm
from liger_kernel.transformers.rope import liger_rotary_pos_emb
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from transformers.models.qwen3 import modeling_qwen3

from halo.kernels.rms_norm_rotary import rms_norm_rotary
from halo.model_loading.liger.dispatch import apply_liger_kernel
from halo.models.families import qwen3
from halo.models.families.qwen3 import UPSTREAM_ATTENTION_FORWARD, apply_qwen3_patches, warm_qwen3_kernels
from tests.common.harness import gpu_test_main, record_check

# (batch, positions, query heads, key heads, head width, table batch, first position). Qwen3-4B has 32 query and 8 key
# heads of 128. Liger changes from its row kernels to its block kernels at 32,768 rows, and the two round a row's sum
# of squares differently: these layouts keep every tensor under that count, one table per batch and one per row.
ROW_KERNEL_LAYOUTS = (
    (1, 1023, 32, 8, 128, 1, 7),
    (2, 500, 32, 8, 128, 1, 3),
    (2, 3, 1, 1, 2, 2, 0),
    (3, 2, 2, 1, 4, 1, 0),
)
# At 1,024 positions the queries hold exactly 32,768 rows and the keys sit under it, at 4,097 both sit over it with a
# ragged last block, and the last layout is off the power of two.
BLOCK_KERNEL_LAYOUTS = (
    (1, 1024, 32, 8, 128, 1, 0),
    (1, 4097, 32, 8, 128, 1, 100000),
    (2, 2048, 32, 8, 128, 2, 0),
    (3, 700, 20, 5, 96, 1, 31),
)
LAYOUTS = ROW_KERNEL_LAYOUTS + BLOCK_KERNEL_LAYOUTS
# Above the row count, the share of elements off Liger's bits and their distance over the tensor's largest magnitude.
MAX_DIFFERING_SHARE = 1e-4
MAX_RELATIVE_GAP = 2.0**-5
ROPE_THETA = 1_000_000.0
EPS = 1e-6


def _tables(table_batch: int, positions: int, width: int, first: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Qwen3's tables: each batch row starts ``first`` positions further on, and both halves hold the same angles."""
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, width, 2, device="cuda", dtype=torch.float32) / width))
    starts = first + 1000 * torch.arange(table_batch, device="cuda", dtype=torch.float32)
    position_ids = starts[:, None] + torch.arange(positions, device="cuda", dtype=torch.float32)[None, :]
    freqs = position_ids[..., None] * inv_freq
    angles = torch.cat((freqs, freqs), dim=-1)
    return angles.cos().to(torch.bfloat16), angles.sin().to(torch.bfloat16)


def _inputs(layout):
    batch, positions, q_heads, k_heads, width, table_batch, first = layout
    torch.manual_seed(sum(layout))

    def heads(count, scale):
        values = (torch.randn(batch, positions, count, width, device="cuda") * scale).to(torch.bfloat16)
        if positions >= 3:
            values[:, 1] = 0.0
            values[:, 2] = -0.0
        return values

    weights = [(torch.randn(width, device="cuda") * 0.5 + 1.0).to(torch.bfloat16) for _ in range(2)]
    grads = heads(q_heads, 1e-3), heads(k_heads, 1e-3)
    return heads(q_heads, 3.0), heads(k_heads, 3.0), weights, _tables(table_batch, positions, width, first), grads


def _liger_norm(weight: torch.Tensor, row_mode: bool | None = None) -> LigerRMSNorm:
    norm = LigerRMSNorm(weight.shape[0], eps=EPS, row_mode=row_mode).to(device="cuda", dtype=torch.bfloat16)
    norm.weight.data.copy_(weight)
    return norm


def _liger(q, k, weights, cos, sin, row_mode: bool | None = None):
    """The model's sequence: each norm on the ``[B, S, H, D]`` view, then the rotary on the transposed pair."""
    q_norm, k_norm = (_liger_norm(weight, row_mode) for weight in weights)
    q_out, k_out = liger_rotary_pos_emb(q_norm(q).transpose(1, 2), k_norm(k).transpose(1, 2), cos, sin)
    return (q_out, k_out), (q_norm.weight, k_norm.weight)


def _kernel(q, k, weights, cos, sin):
    weights = [weight.clone().requires_grad_() for weight in weights]
    q_out, k_out = rms_norm_rotary(q, weights[0], EPS, k, weights[1], EPS, cos, sin)
    return (q_out.transpose(1, 2), k_out.transpose(1, 2)), weights


def _outputs_and_gradients(fn, layout) -> dict[str, torch.Tensor]:
    """Liger's RoPE and backward write in place, so each side gets its own inputs and gradient copies."""
    q, k, weights, (cos, sin), grads = _inputs(layout)
    q, k = q.requires_grad_(), k.requires_grad_()
    outs, weight_leaves = fn(q, k, weights, cos, sin)
    kept = [out.detach().clone() for out in outs]
    grads = [grad.transpose(1, 2).clone() for grad in grads]
    dq, dk, dq_weight, dk_weight = torch.autograd.grad(outs, (q, k, *weight_leaves), grads)
    return {"q": kept[0], "k": kept[1], "dq": dq, "dk": dk, "dq_weight": dq_weight, "dk_weight": dk_weight}


def _differing_bits(ours: torch.Tensor, theirs: torch.Tensor) -> int:
    return (ours.contiguous().view(torch.int16) != theirs.contiguous().view(torch.int16)).sum().item()


def _liger_row_kernels(q, k, weights, cos, sin):
    return _liger(q, k, weights, cos, sin, row_mode=True)


def test_matches_ligers_three_launches():
    for layout in LAYOUTS:
        ours = _outputs_and_gradients(_kernel, layout)
        theirs = _outputs_and_gradients(_liger, layout)
        row_kernels = _outputs_and_gradients(_liger_row_kernels, layout)
        for name, reference in theirs.items():
            kernel = ours[name]
            assert kernel.dtype == reference.dtype and kernel.shape == reference.shape, f"{layout} {name}"
            assert torch.isfinite(reference).all() and reference.abs().sum().item() > 0, f"{layout} {name}: empty"
            differing = _differing_bits(kernel, reference)
            if layout in ROW_KERNEL_LAYOUTS:
                assert differing == 0, f"{layout} {name}: {differing} of {reference.numel()} elements differ"
                continue
            if name in ("q", "k"):
                off_rows = _differing_bits(kernel, row_kernels[name])
                assert off_rows == 0, f"{layout} {name}: {off_rows} elements off Liger's row kernels"
            gap = (kernel.float() - reference.float()).abs().max().item()
            scale = reference.float().abs().max().item()
            assert differing <= MAX_DIFFERING_SHARE * reference.numel() and gap <= MAX_RELATIVE_GAP * scale, (
                f"{layout} {name}: {differing} of {reference.numel()} elements differ, largest gap {gap} of {scale}"
            )
        if layout[1] >= 3:
            assert torch.signbit(theirs["q"][theirs["q"] == 0]).any(), f"{layout}: the reference holds no -0"


def test_a_frozen_weight_and_a_frozen_input_get_no_gradient():
    q, k, weights, (cos, sin), grads = _inputs(BLOCK_KERNEL_LAYOUTS[-1])
    q_weight = weights[0].clone().requires_grad_()
    q_out, k_out = rms_norm_rotary(q, q_weight, EPS, k.requires_grad_(), weights[1], EPS, cos, sin)
    dq_weight, dk = torch.autograd.grad((q_out, k_out), (q_weight, k), grads)
    reference = _outputs_and_gradients(_kernel, BLOCK_KERNEL_LAYOUTS[-1])
    assert _differing_bits(dq_weight, reference["dq_weight"]) == 0 and _differing_bits(dk, reference["dk"]) == 0


def _tiny_qwen3(dtype: torch.dtype):
    """Liger on the norms and the rotary alone, so SDPA and the eager MLP make both forwards repeat bit for bit."""
    config = CONFIG_MAPPING["qwen3"](
        vocab_size=128,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=512,
    )
    apply_liger_kernel(config, {"rope": True, "rms_norm": True, "swiglu": False, "cross_entropy": False})
    apply_qwen3_patches()
    torch.manual_seed(0)
    model = modeling_qwen3.Qwen3ForCausalLM(config).to(device="cuda", dtype=dtype)
    model.config._attn_implementation = "sdpa"
    warm_qwen3_kernels(model)
    return model


def _loss_and_gradients(model, input_ids):
    model.zero_grad()
    loss = model(input_ids=input_ids, labels=input_ids, use_cache=False).loss
    loss.backward()
    return loss.detach(), {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


def test_the_patched_qwen3_attention_returns_the_stock_loss_and_gradients():
    model = _tiny_qwen3(torch.bfloat16)
    input_ids = torch.randint(0, 128, (2, 300), device="cuda")
    with mock.patch.object(qwen3, "rms_norm_rotary", wraps=rms_norm_rotary) as kernel:
        loss, grads = _loss_and_gradients(model, input_ids)
        assert kernel.call_count == model.config.num_hidden_layers, f"the kernel ran {kernel.call_count} times"
    with mock.patch.object(modeling_qwen3.Qwen3Attention, "forward", UPSTREAM_ATTENTION_FORWARD):
        stock_loss, stock_grads = _loss_and_gradients(model, input_ids)
    assert torch.equal(loss, stock_loss), f"loss {loss.item()} against stock {stock_loss.item()}"
    assert grads.keys() == stock_grads.keys() and any("q_norm" in name for name in grads)
    for name, stock in stock_grads.items():
        differing = _differing_bits(grads[name], stock)
        assert differing == 0, f"{name}: {differing} of {stock.numel()} gradient elements differ"


def test_a_cached_forward_runs_the_kernel_and_an_fp32_or_oversized_one_does_not():
    input_ids = torch.randint(0, 128, (1, 40), device="cuda")
    with mock.patch.object(qwen3, "rms_norm_rotary", wraps=rms_norm_rotary) as kernel, torch.no_grad():
        _tiny_qwen3(torch.float32)(input_ids=input_ids, use_cache=False)
        assert kernel.call_count == 0, "an fp32 model ran the bf16 kernel"
        bf16 = _tiny_qwen3(torch.bfloat16)
        cached = bf16(input_ids=input_ids, use_cache=True)
        assert kernel.call_count == bf16.config.num_hidden_layers, "a cached forward left the kernel"
        with mock.patch.object(qwen3, "_KERNEL_BELOW_QUERY_ELEMENTS", input_ids.numel() * 4 * 64):
            bf16(input_ids=input_ids, use_cache=False)
        assert kernel.call_count == bf16.config.num_hidden_layers, "queries at the size limit ran the kernel"
    with mock.patch.object(modeling_qwen3.Qwen3Attention, "forward", UPSTREAM_ATTENTION_FORWARD), torch.no_grad():
        stock = bf16(input_ids=input_ids, use_cache=True)
    assert torch.equal(cached.logits, stock.logits)
    for ours, theirs in zip(cached.cache.layers, stock.cache.layers, strict=True):
        assert torch.equal(ours.keys, theirs.keys) and torch.equal(ours.values, theirs.values)


@gpu_test_main(exact_world_size=1, prefix="rms_norm_rotary_kernel", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "matches_liger", test_matches_ligers_three_launches)
    record_check(checks, "frozen_leaves", test_a_frozen_weight_and_a_frozen_input_get_no_gradient)
    record_check(
        checks, "qwen3_loss_and_gradients", test_the_patched_qwen3_attention_returns_the_stock_loss_and_gradients
    )
    record_check(checks, "qwen3_dispatch", test_a_cached_forward_runs_the_kernel_and_an_fp32_or_oversized_one_does_not)
    return {"checks": checks}


if __name__ == "__main__":
    run()
