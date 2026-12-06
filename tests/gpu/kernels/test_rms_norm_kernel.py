#!/usr/bin/env python
"""Halo's Triton RMSNorm against an fp64 copy of torch's fused norm, no worse than torch's own bf16 kernel, forward and
backward, with and without a weight and with an fp32 weight; repeatable bitwise; Muse Glimmer's patched norms against
their upstream forwards in the layouts the model runs, its residual junction and its patched MLP; the ``1 + w`` scale
formed in the kernel against the one summed ahead of it, bit for bit; and, after Glimmer's warm-up, no compile for any
row count, its rotary embedding included."""

import torch
import torch.nn.functional as F
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerRMSNorm,
    MuseGlimmerTextCenteredRMSNorm,
    MuseGlimmerTextMLP,
)

from halo.kernels import fused_glu, rotary
from halo.kernels import rms_norm as kernels
from halo.kernels.rms_norm import rms_norm, rms_norm_add_rms_norm
from halo.models.families.muse_glimmer import (
    UPSTREAM_CENTERED_RMS_NORM_FORWARD,
    UPSTREAM_MLP_FORWARD,
    UPSTREAM_RMS_NORM_FORWARD,
    apply_muse_glimmer_patches,
    warm_muse_glimmer_kernels,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

EPS = 1e-6
# A kernel output or gradient holds under this many times torch's own error at the same dtype, or this floor.
STOCK_ERROR_RATIO = 1.5
ERROR_FLOOR = 1e-6
# (rows, width): Muse Glimmer's head and hidden widths, other head widths, an odd width, and ragged row counts.
SHAPES = ((4096, 128), (513, 6656), (4096, 256), (37, 2816), (1, 96), (2049, 512))
_KERNEL_FUNCTIONS = (
    kernels._rms_norm_fwd_kernel,
    kernels._rms_norm_bwd_kernel,
    kernels._norm_add_norm_fwd_kernel,
    kernels._norm_add_norm_bwd_kernel,
    fused_glu._glu_fwd_kernel,
    fused_glu._glu_bwd_kernel,
    rotary._rotary_kernel,
    rotary._head_norm_rotary_fwd_kernel,
    rotary._head_norm_rotary_bwd_kernel,
)
# Triton specializes an integer argument on divisibility by 16, so 512 and 4096 are in beside the odd counts.
ROW_COUNTS = (1, 37, 512, 513, 4096, 4100)
# A small Muse Glimmer text layout: the release's head_dim, a hidden size off the power of two.
HIDDEN, HEADS, HEAD_DIM, INTERMEDIATE = 832, 4, 128, 2496


def _outputs(fn, x, weight, dy):
    x = x.detach().clone().requires_grad_()
    weight = None if weight is None else weight.detach().clone().requires_grad_()
    out = fn(x, weight)
    out.backward(dy)
    return out, x.grad, None if weight is None else weight.grad


def _stock(x, weight):
    if weight is not None and weight.dtype != x.dtype:
        return F.rms_norm(x.float(), (x.shape[-1],), weight.float(), EPS).type_as(x)
    return F.rms_norm(x, (x.shape[-1],), weight, EPS)


def _kernel(x, weight):
    return rms_norm(x, weight, EPS)


def _inputs(rows: int, width: int, weight_dtype: torch.dtype | None):
    torch.manual_seed(rows * width)
    x = (torch.randn(rows, width, device="cuda") * 3).bfloat16()
    weight = None if weight_dtype is None else torch.empty(width, device="cuda").normal_(1.0, 0.1).to(weight_dtype)
    return x, weight, torch.randn(rows, width, device="cuda").bfloat16()


def _assert_close_to_fp64(ours, stock, reference, label: str) -> None:
    for name, kernel, torch_out, exact in zip(("out", "dx", "dweight"), ours, stock, reference, strict=True):
        if exact is None:
            continue
        bound = max(STOCK_ERROR_RATIO * fro_rel_err(torch_out, exact), ERROR_FLOOR)
        error = fro_rel_err(kernel, exact)
        assert error <= bound, f"{name} at {label}: {error:.2e} > {bound:.2e}"


def test_matches_fp64_no_worse_than_torch(weight_dtype):
    for rows, width in SHAPES:
        x, weight, dy = _inputs(rows, width, weight_dtype)
        reference = _outputs(_stock, x.double(), None if weight is None else weight.double(), dy.double())
        stock, ours = _outputs(_stock, x, weight, dy), _outputs(_kernel, x, weight, dy)
        assert ours[0].dtype == x.dtype and (weight is None or ours[2].dtype == weight.dtype)
        _assert_close_to_fp64(ours, stock, reference, f"{(rows, width)}, weight {weight_dtype}")


def test_a_frozen_weight_gets_no_gradient():
    x, weight, dy = _inputs(64, 256, torch.bfloat16)
    x.requires_grad_()
    rms_norm(x, weight, EPS).backward(dy)
    assert x.grad is not None and weight.grad is None


def test_runs_repeat_bitwise():
    x, weight, dy = _inputs(4100, 256, torch.bfloat16)
    first, second = _outputs(_kernel, x, weight, dy), _outputs(_kernel, x, weight, dy)
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


def _same_bits(ours: torch.Tensor, theirs: torch.Tensor) -> bool:
    bits = torch.int32 if theirs.dtype == torch.float32 else torch.int16
    return ours.dtype == theirs.dtype and torch.equal(ours.contiguous().view(bits), theirs.contiguous().view(bits))


def test_one_plus_matches_the_summed_weight_bitwise(weight_dtype):
    """A centered norm and the junction of two, with trainable weights: every output and gradient, the weights'
    included, equals the one the kernels return for ``1.0 + weight.float()`` summed on the host."""
    torch.manual_seed(3)
    weights = [(torch.randn(HIDDEN, device="cuda") * 0.3).to(weight_dtype).requires_grad_() for _ in range(2)]
    x, residual = ((torch.randn(2, 301, HIDDEN, device="cuda") * 3).bfloat16().requires_grad_() for _ in range(2))
    grads = [torch.randn(2, 301, HIDDEN, device="cuda").bfloat16() for _ in range(2)]

    def norm(scale, **mode):
        return (rms_norm(x, scale(weights[0]), EPS, **mode),)

    def junction(scale, **mode):
        return rms_norm_add_rms_norm(x, residual, scale(weights[0]), EPS, scale(weights[1]), 1e-5, **mode)

    for name, forward in (("norm", norm), ("junction", junction)):
        results = []
        for scale, mode in ((lambda w: w, {"one_plus": True}), (lambda w: 1.0 + w.float(), {})):
            outputs = forward(scale, **mode)
            leaves = (x, weights[0]) if name == "norm" else (x, residual, *weights)
            results.append((*outputs, *torch.autograd.grad(outputs, leaves, grads[: len(outputs)])))
        for index, (ours, theirs) in enumerate(zip(*results, strict=True)):
            assert _same_bits(ours, theirs), f"{name} tensor {index} differs for {weight_dtype} weights"
            assert torch.isfinite(theirs).all() and theirs.abs().sum().item() > 0, f"{name} tensor {index} is empty"


def _glimmer_cases():
    """(module, input, label): a trained centered norm, the final norm, and the head norm on the attention's
    ``[B, H, S, D]`` view of a ``[B, S, H, D]`` projection."""
    torch.manual_seed(0)
    centered = MuseGlimmerTextCenteredRMSNorm(HIDDEN, eps=EPS)
    torch.nn.init.normal_(centered.weight, 0.0, 0.3)
    final = MuseGlimmerRMSNorm(HIDDEN, eps=EPS)
    torch.nn.init.normal_(final.weight, 1.0, 0.3)
    head = MuseGlimmerRMSNorm(eps=EPS, with_scale=False)
    hidden = (torch.randn(2, 300, HIDDEN, device="cuda") * 3).bfloat16()
    heads = (torch.randn(2, 300, HEADS * HEAD_DIM, device="cuda") * 3).bfloat16().view(2, 300, HEADS, HEAD_DIM)
    return (
        (centered.cuda().bfloat16(), hidden, "centered"),
        (final.cuda().bfloat16(), hidden, "final"),
        (head.cuda(), heads.transpose(1, 2), "head"),
    )


def _module_outputs(module, forward, x, dy):
    x = x.detach().clone().requires_grad_()
    for p in module.parameters():
        p.grad = None
    out = forward(module, x)
    out.backward(dy)
    weight = getattr(module, "weight", None)
    return out, x.grad, None if weight is None else weight.grad.clone()


def test_patched_glimmer_norms_match_upstream():
    """The patched forwards hold the fp64 reference no worse than upstream's eager fp32 forward, keep its layout, and
    give the same output dtype."""
    apply_muse_glimmer_patches()
    for module, x, label in _glimmer_cases():
        upstream = (
            UPSTREAM_CENTERED_RMS_NORM_FORWARD
            if isinstance(module, MuseGlimmerTextCenteredRMSNorm)
            else UPSTREAM_RMS_NORM_FORWARD
        )
        dy = torch.randn_like(x, dtype=torch.float32).bfloat16()
        stock = _module_outputs(module, upstream, x, dy)
        ours = _module_outputs(module, type(module).forward, x, dy)
        reference = _module_outputs(module.double(), upstream, x.double(), dy.double())
        module.bfloat16()
        assert ours[0].dtype == stock[0].dtype, label
        assert ours[0].stride() == stock[0].stride(), f"{label}: {ours[0].stride()} != {stock[0].stride()}"
        _assert_close_to_fp64(ours, stock, reference, label)


def test_residual_junction_matches_the_upstream_chain():
    """``post`` norm, residual add and ``pre`` norm as the decoder layer chains them upstream, with trained weights:
    both outputs and every gradient hold the fp64 reference no worse than the upstream chain."""
    apply_muse_glimmer_patches()
    torch.manual_seed(2)
    post, pre = (MuseGlimmerTextCenteredRMSNorm(HIDDEN, eps=EPS) for _ in range(2))
    for norm in (post, pre):
        torch.nn.init.normal_(norm.weight, 0.0, 0.3)
    norms = torch.nn.ModuleList((post, pre)).cuda().bfloat16()
    x, residual = ((torch.randn(2, 300, HIDDEN, device="cuda") * 3).bfloat16() for _ in range(2))
    grads = [torch.randn(2, 300, HIDDEN, device="cuda").bfloat16() for _ in range(2)]

    def upstream(x, residual):
        total = residual + UPSTREAM_CENTERED_RMS_NORM_FORWARD(post, x)
        return total, UPSTREAM_CENTERED_RMS_NORM_FORWARD(pre, total)

    def fused(x, residual):
        return rms_norm_add_rms_norm(
            x, residual, 1.0 + post.weight.float(), post.eps, 1.0 + pre.weight.float(), pre.eps
        )

    def run(forward, inputs, outputs_grad):
        inputs = [t.detach().clone().requires_grad_() for t in inputs]
        norms.zero_grad(set_to_none=True)
        outputs = forward(*inputs)
        torch.autograd.backward(outputs, outputs_grad)
        return (*outputs, *(t.grad for t in inputs), post.weight.grad.clone(), pre.weight.grad.clone())

    stock, ours = run(upstream, (x, residual), grads), run(fused, (x, residual), grads)
    norms.double()
    reference = run(upstream, (x.double(), residual.double()), [g.double() for g in grads])
    names = ("sum", "out", "dx", "dresidual", "dpost_w", "dpre_w")
    for name, kernel, torch_out, exact in zip(names, ours, stock, reference, strict=True):
        bound = max(STOCK_ERROR_RATIO * fro_rel_err(torch_out, exact), ERROR_FLOOR)
        error = fro_rel_err(kernel, exact)
        assert error <= bound, f"junction {name}: {error:.2e} > {bound:.2e}"


def _tiny_text_config() -> MuseGlimmerTextConfig:
    return MuseGlimmerTextConfig(
        hidden_size=HIDDEN, head_dim=HEAD_DIM, num_attention_heads=HEADS, intermediate_size=INTERMEDIATE
    )


def test_patched_glimmer_mlp_matches_upstream():
    """The fused ``silu(gate) * up`` rounds once where upstream rounds the SiLU first; the output and every gradient
    hold the fp64 reference no worse than upstream does."""
    apply_muse_glimmer_patches()
    torch.manual_seed(1)
    mlp = MuseGlimmerTextMLP(_tiny_text_config()).cuda().bfloat16()
    x = torch.randn(2, 300, HIDDEN, device="cuda").bfloat16()
    dy = torch.randn(2, 300, HIDDEN, device="cuda").bfloat16()

    def run(module, forward, inputs, grad):
        inputs = inputs.detach().clone().requires_grad_()
        module.zero_grad(set_to_none=True)
        out = forward(module, inputs)
        out.backward(grad)
        return out, inputs.grad, module.gate_proj.weight.grad.clone(), module.up_proj.weight.grad.clone()

    stock, ours = run(mlp, UPSTREAM_MLP_FORWARD, x, dy), run(mlp, MuseGlimmerTextMLP.forward, x, dy)
    reference = run(mlp.double(), UPSTREAM_MLP_FORWARD, x.double(), dy.double())
    for name, kernel, torch_out, exact in zip(("out", "dx", "dgate_w", "dup_w"), ours, stock, reference, strict=True):
        bound = max(STOCK_ERROR_RATIO * fro_rel_err(torch_out, exact), ERROR_FLOOR)
        error = fro_rel_err(kernel, exact)
        assert error <= bound, f"mlp {name}: {error:.2e} > {bound:.2e}"


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def _clear_kernel_caches() -> None:
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()


class _TinyGlimmerText(torch.nn.Module):
    """The kernel layout of a Muse Glimmer text model: a centered and a final norm, the embedding and head norms, the
    MLP."""

    def __init__(self):
        super().__init__()
        self.config = _tiny_text_config()
        self.centered = MuseGlimmerTextCenteredRMSNorm(HIDDEN, eps=EPS)
        self.final = MuseGlimmerRMSNorm(HIDDEN, eps=EPS)
        self.embed_norm = MuseGlimmerRMSNorm(eps=EPS, with_scale=False)
        self.head_norm = MuseGlimmerRMSNorm(eps=EPS, with_scale=False)
        self.mlp = MuseGlimmerTextMLP(self.config)

    def step(self, rows: int) -> None:
        x = torch.randn(1, rows, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        heads = torch.randn(1, rows, HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        total, normed = rms_norm_add_rms_norm(
            self.centered(self.embed_norm(x)), x, self.centered.weight, EPS, self.centered.weight, EPS, one_plus=True
        )
        hidden = self.final(self.mlp(normed)) + total
        tables = torch.randn(2, 1, rows, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        queries = self.head_norm(heads.transpose(1, 2))
        queries, _ = modeling_muse_glimmer.apply_rotary_pos_emb(queries, queries, *tables)
        fused = rotary.head_norm_rotary_embed(heads, EPS, 3.875, *tables) + rotary.head_norm_rotary_embed(
            heads, EPS, 1.0
        )
        out = hidden.sum() + queries.sum() + fused.sum()
        out.backward()


def test_no_compile_after_the_warm_up_for_any_row_count_or_the_fp32_upcast():
    apply_muse_glimmer_patches()
    model = _TinyGlimmerText().to(device="cuda", dtype=torch.bfloat16)
    _clear_kernel_caches()
    warm_muse_glimmer_kernels(model)
    warm = _compiled_binaries()
    assert warm > 0, "the warm-up compiled nothing"
    for rows in ROW_COUNTS:
        model.step(rows)
    for norm in (model.centered, model.final):
        norm.float()  # The trainer's fp32 upcast of the norm weights after the load; activations stay bf16.
    model.step(37)
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after the warm-up"
    for fn in _KERNEL_FUNCTIONS:
        sizes = [
            p
            for p, name in zip(fn.params, fn.arg_names, strict=True)
            if name in ("n_rows", "width", "heads", "n_positions")
        ]
        assert sizes and not any(p.is_constexpr for p in sizes), f"{fn.__name__} compiles per size"


def test_a_removed_warm_up_is_caught_by_the_count():
    """Negative control: with no warm-up the first step compiles, so the count above would fail."""
    apply_muse_glimmer_patches()
    model = _TinyGlimmerText().to(device="cuda", dtype=torch.bfloat16)
    _clear_kernel_caches()
    model.step(37)
    assert _compiled_binaries() > 0


@gpu_test_main(exact_world_size=1, prefix="rms_norm_kernel", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for weight_dtype in (torch.bfloat16, torch.float32, None):
        record_check(
            checks, f"matches_fp64[{weight_dtype}]", lambda: test_matches_fp64_no_worse_than_torch(weight_dtype)
        )
    for weight_dtype in (torch.bfloat16, torch.float32):
        record_check(
            checks,
            f"one_plus_matches_summed_weight_bitwise[{weight_dtype}]",
            lambda: test_one_plus_matches_the_summed_weight_bitwise(weight_dtype),
        )
    record_check(checks, "frozen_weight", test_a_frozen_weight_gets_no_gradient)
    record_check(checks, "repeatable", test_runs_repeat_bitwise)
    record_check(checks, "glimmer_norms_match_upstream", test_patched_glimmer_norms_match_upstream)
    record_check(checks, "glimmer_mlp_matches_upstream", test_patched_glimmer_mlp_matches_upstream)
    record_check(checks, "residual_junction_matches_upstream", test_residual_junction_matches_the_upstream_chain)
    record_check(
        checks, "no_compile_after_warm_up", test_no_compile_after_the_warm_up_for_any_row_count_or_the_fp32_upcast
    )
    record_check(checks, "no_warm_up_compiles_in_a_step", test_a_removed_warm_up_is_caught_by_the_count)
    return {"checks": checks}


if __name__ == "__main__":
    run()
