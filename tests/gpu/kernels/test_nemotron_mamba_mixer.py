#!/usr/bin/env python
"""Nemotron-H's Mamba block at the release's shape on the CUDA conv kernel, whose packed path and recompute only run
here: documents equal themselves alone, each GC mode equals no GC, the grouped body equals upstream's, the scan on
grouped ``B`` and ``C`` equals fla's on per-head copies, and the recompute stays under its per-token memory bar."""

import functools
import statistics
import time

import torch
import torch.nn.functional as F
from fla.ops.simple_gla import chunk_simple_gla
from torch.utils.checkpoint import checkpoint
from transformers import NemotronHConfig
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.kernels import mamba_scan
from halo.kernels.fla_launch import apply_fla_launch_options
from halo.kernels.mamba_scan import mamba_chunk_scan_fla
from halo.models.families import nemotron_h
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import NEMOTRON_H_RELEASE_TEXT_CONFIG
from tests.common.nemotron_h import nemotron_h_lightning_config
from tests.common.numerics import fro_rel_err, max_abs_rel_err
from tests.common.rank_log import log
from tests.cpu.kernels.mamba_scan_reference import pin_scan_autotune_first_fit

_LAYER = 0
_SEED = 1234
_DOCUMENTS = {
    "even": (512,) * 16,
    "skewed": (4096, 2048, 1024, 512, 256, 128, 64, 64),
    "short": (128,) * 64,
}
_ROW_TOKENS = 8192
_LONG_ROW_TOKENS = 32768
# Stock init hides a crossed boundary below rounding.
_IN_PROJ_SCALE = 50.0
# bf16 at the block's output, a document against itself alone.
_ISOLATED = 2e-2
_CROSSED = 1e-1
_FP32_SCAN = 1e-5
_GC_GRAD_REL = 5e-3
# Peak net of the block's gradients, reentrant recompute, with the per-group scan.
_RECOMPUTE_MB_PER_TOKEN = 0.85
_TIMED_PASSES = 5
# The input kernels round as eager rounds; only sums over a head's values and over rows change order.
_SCAN_INPUT_GRAD_REL = 1e-3
# Upstream's default clamp and the release's (0, inf): the first masks some time steps out of the gradient.
_TIME_STEP_LIMITS = ((1e-3, 0.1), (0.0, float("inf")))
# Mamba layouts the scan runs: Super VL's 16 heads per group and Lightning's 8.
_SCAN_LAYOUTS = {"super": NEMOTRON_H_RELEASE_TEXT_CONFIG, "lightning": nemotron_h_lightning_config()}
_SCAN_TIMED_PASSES = 10


def _block(device: torch.device) -> nemotron_modeling.NemotronHBlock:
    torch.manual_seed(_SEED)
    config = NemotronHConfig(**NEMOTRON_H_RELEASE_TEXT_CONFIG)
    config._attn_implementation = "sdpa"
    block = nemotron_modeling.NemotronHBlock(config, layer_idx=_LAYER)
    assert isinstance(block.mixer, nemotron_modeling.NemotronHMamba2Mixer), "the release's layer 0 is Mamba"
    with torch.no_grad():
        block.mixer.in_proj.weight.mul_(_IN_PROJ_SCALE)
    return block.to(device=device, dtype=torch.bfloat16).train()


def _hidden(tokens: int, device: torch.device) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(_SEED)
    hidden_size = NEMOTRON_H_RELEASE_TEXT_CONFIG["hidden_size"]
    return torch.randn(1, tokens, hidden_size, generator=generator, device=device, dtype=torch.bfloat16)


def _seq_idx(lengths: tuple[int, ...], device: torch.device) -> torch.Tensor:
    return (
        torch.cat([torch.full((length,), index, device=device) for index, length in enumerate(lengths)])
        .int()
        .unsqueeze(0)
    )


def _spans(lengths: tuple[int, ...]) -> list[tuple[int, int]]:
    edges = torch.tensor([0, *lengths]).cumsum(0).tolist()
    return list(zip(edges[:-1], edges[1:], strict=True))


def _graph_names(output: torch.Tensor) -> set[str]:
    seen, stack, names = set(), [output.grad_fn], set()
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        names.add(type(node).__name__)
        stack.extend(next_node for next_node, _ in node.next_functions)
    return names


def test_the_conv_kernel_runs(device: torch.device) -> None:
    """The stack's proof of what it measured: the graph holds the kernel's backward, not a cuDNN convolution."""
    block = _block(device)
    names = _graph_names(block(_hidden(2048, device)))
    assert any("CausalConv1d" in name for name in names), sorted(names)
    assert not any(name.startswith("Convolution") for name in names), sorted(names)


def test_a_document_equals_itself_alone(device: torch.device, lengths: tuple[int, ...]) -> None:
    block = _block(device)
    hidden = _hidden(sum(lengths), device)
    with torch.no_grad():
        row = block(hidden, seq_idx=_seq_idx(lengths, device)).float()
        whole = block(hidden).float()
        alone = torch.cat([block(hidden[:, start:stop]).float() for start, stop in _spans(lengths)], dim=1)
    isolated, crossed = max_abs_rel_err(row, alone), max_abs_rel_err(whole, alone)
    log(f"  {len(lengths)} documents: isolated {isolated:.2e}, whole-row control {crossed:.2e}")
    assert isolated <= _ISOLATED, f"a document moved by {isolated}"
    assert crossed >= _CROSSED, f"the whole row moved only {crossed}, so the row tests nothing"


def test_upstreams_scan_refuses_the_marker(device: torch.device, stock_scan, stock_fused) -> None:
    """Upstream's dispatch raises on ``seq_idx`` without ``mamba-ssm``, so a packed row needs both replacements."""
    nemotron_modeling.mamba2_chunk_scan, patched_scan = stock_scan, nemotron_modeling.mamba2_chunk_scan
    nemotron_modeling.mamba2_split_conv1d_scan_combined, patched_fused = (
        stock_fused,
        nemotron_modeling.mamba2_split_conv1d_scan_combined,
    )
    lengths = _DOCUMENTS["even"]
    try:
        block = _block(device)
        try:
            with torch.no_grad():
                block(_hidden(sum(lengths), device), seq_idx=_seq_idx(lengths, device))
        except ValueError as error:
            assert "keep packed sequences apart" in str(error), error
        else:
            raise AssertionError("upstream took a packed row, so its dispatch no longer refuses and the pin is moot")
    finally:
        nemotron_modeling.mamba2_chunk_scan = patched_scan
        nemotron_modeling.mamba2_split_conv1d_scan_combined = patched_fused


def test_the_grouped_body_equals_upstreams(device: torch.device, stock_scan) -> None:
    """On the kernel's fp32 path, where the CPU suite cannot reach a GEMM: output and gradients."""
    block = _block(device)
    captured: dict[str, torch.Tensor] = {}
    scan = nemotron_modeling.mamba2_chunk_scan

    def capture(hidden_states, dt, A, B, C, **kwargs):
        captured.update(hidden_states=hidden_states.detach(), dt=dt.detach(), B=B.detach(), C=C.detach())
        captured.update(arguments=(A.detach(), kwargs))
        return scan(hidden_states, dt, A, B, C, **kwargs)

    nemotron_modeling.mamba2_chunk_scan = capture
    try:
        with torch.no_grad():
            block(_hidden(_ROW_TOKENS, device))
    finally:
        nemotron_modeling.mamba2_chunk_scan = scan
    A, kwargs = captured.pop("arguments")
    results = []
    for function in (stock_scan, nemotron_h._document_chunk_scan):
        # At fp32, where a leaf's stored gradient keeps what the body computed.
        inputs = {key: value.float().requires_grad_(True) for key, value in captured.items()}
        output = function(**inputs, A=A, **kwargs)
        output.float().pow(2).sum().backward()
        results.append((output.detach(), {key: value.grad for key, value in inputs.items()}))
    (upstream, upstream_grads), (ours, grads) = results
    assert max_abs_rel_err(ours, upstream) <= _FP32_SCAN
    for key, upstream_grad in upstream_grads.items():
        assert fro_rel_err(grads[key], upstream_grad) <= _FP32_SCAN, key


def _eager_input_scan(hidden_states, dt, A, B, C, D, dt_bias, dt_limit):
    """The grouped scan fed by eager torch ops, its inputs built as before the fused input kernels."""
    dt = torch.clamp(F.softplus(dt + dt_bias.to(dt.dtype)), min=dt_limit[0], max=dt_limit[1]).float()
    x_f = hidden_states.float()
    v = (x_f * dt[..., None]).to(hidden_states.dtype)
    out, _ = mamba_scan._GroupedChunkScan.apply(C, B, v, A.float() * dt, None, False, None, None)
    return out.float() + D[..., None].float() * x_f


def test_the_scan_inputs_equal_eager(device: torch.device, dt_limit: tuple[float, float]) -> None:
    """On strided views laid out as the mixer's projections: the same output bit for bit, gradients within rounding."""
    config = NEMOTRON_H_RELEASE_TEXT_CONFIG
    heads, head_dim = config["mamba_num_heads"], config["mamba_head_dim"]
    groups, state = config["n_groups"], config["ssm_state_size"]
    inner, conv_dim = heads * head_dim, heads * head_dim + 2 * groups * state
    generator = torch.Generator(device=device).manual_seed(_SEED)

    def leaf(*shape, dtype=torch.bfloat16, scale=1.0):
        values = torch.randn(*shape, generator=generator, device=device, dtype=torch.float32) * scale
        return values.to(dtype).requires_grad_(True)

    # Wide enough that some steps pass softplus's threshold of 20 and some fall under the clamp's floor.
    projected = leaf(2, 1024, inner + conv_dim + heads, scale=8.0)
    conv_out = leaf(2, 1024, conv_dim)
    dt_bias, a_log, d = leaf(heads, dtype=torch.float32), leaf(heads, dtype=torch.float32), leaf(heads)
    leaves = {"projected": projected, "conv_out": conv_out, "dt_bias": dt_bias, "A_log": a_log, "D": d}

    def run(scan):
        dt = projected[..., inner + conv_dim :]
        hidden_states, B, C = conv_out.split([inner, groups * state, groups * state], dim=-1)
        output = scan(
            hidden_states.view(2, 1024, heads, head_dim),
            dt,
            -torch.exp(a_log),
            B.view(2, 1024, groups, state),
            C.view(2, 1024, groups, state),
            d,
            dt_bias,
            dt_limit,
        )
        grads = torch.autograd.grad(output.pow(2).sum(), list(leaves.values()))
        return output.detach(), dict(zip(leaves, grads, strict=True))

    def fused(hidden_states, dt, A, B, C, D, dt_bias, dt_limit):
        return mamba_chunk_scan_fla(hidden_states, dt, A, B, C, D, dt_bias, None, True, dt_limit, False)[0]

    (eager, eager_grads), (ours, grads) = run(_eager_input_scan), run(fused)
    assert torch.equal(ours, eager), f"the output moved by {max_abs_rel_err(ours, eager):.2e}"
    errors = {name: fro_rel_err(grads[name], eager_grads[name]) for name in leaves}
    log(f"  limit {dt_limit}: " + " ".join(f"{name}={error:.1e}" for name, error in errors.items()))
    assert all(error <= _SCAN_INPUT_GRAD_REL for error in errors.values()), errors


def test_a_nan_time_step_stays_nan(device: torch.device) -> None:
    """A NaN time step must reach the output as eager's does, so the step guard sees it."""
    heads, head_dim, groups, state = 8, 64, 2, 128
    generator = torch.Generator(device=device).manual_seed(_SEED)

    def leaf(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, generator=generator, device=device, dtype=torch.float32).to(dtype)

    x, dt = leaf(1, 256, heads, head_dim), leaf(1, 256, heads)
    dt[0, 100, 3] = float("nan")
    args = (x, dt, -torch.exp(leaf(heads, dtype=torch.float32)), leaf(1, 256, groups, state))
    args += (leaf(1, 256, groups, state), leaf(heads), leaf(heads, dtype=torch.float32))
    eager = _eager_input_scan(*args, (0.0, float("inf")))
    ours = mamba_chunk_scan_fla(*args, None, True, (0.0, float("inf")), False)[0]
    assert eager.isnan().any(), "the eager chain no longer propagates a NaN time step"
    assert torch.equal(ours.isnan(), eager.isnan())


def _copied_heads_scan(hidden_states, dt, A, B, C, D, dt_bias, dt_limit, cu_seqlens):
    """The scan on fla's ``chunk_simple_gla`` over per-head copies of ``B`` and ``C``, after the same input kernels."""
    v, g, residual = mamba_scan._ScanInputs.apply(hidden_states, dt, dt_bias, A.float(), D, True, dt_limit)
    heads_per_group = hidden_states.shape[2] // B.shape[2]
    out, _ = chunk_simple_gla(
        q=C.repeat_interleave(heads_per_group, dim=2),
        k=B.repeat_interleave(heads_per_group, dim=2),
        v=v,
        g=g,
        scale=1.0,
        state_v_first=True,
        cu_seqlens=cu_seqlens,
    )
    return out.float() + residual


def _grouped_heads_scan(hidden_states, dt, A, B, C, D, dt_bias, dt_limit, cu_seqlens):
    return mamba_chunk_scan_fla(
        hidden_states, dt, A, B, C, D, dt_bias, None, True, dt_limit, False, cu_seqlens=cu_seqlens
    )[0]


def _scan_on_projections(device: torch.device, config: dict, tokens: int, lengths: tuple[int, ...] | None):
    """A runner of one scan on one row of strided views laid out as the mixer's projections: returns the output and
    the gradients of its leaves."""
    heads, head_dim = config["mamba_num_heads"], config["mamba_head_dim"]
    groups, state = config["n_groups"], config["ssm_state_size"]
    inner, conv_dim = heads * head_dim, heads * head_dim + 2 * groups * state
    generator = torch.Generator(device=device).manual_seed(_SEED)

    def leaf(*shape, dtype=torch.bfloat16, scale=1.0):
        values = torch.randn(*shape, generator=generator, device=device, dtype=torch.float32) * scale
        return values.to(dtype).requires_grad_(True)

    projected, conv_out = leaf(1, tokens, inner + conv_dim + heads), leaf(1, tokens, conv_dim)
    dt_bias, a_log, d = leaf(heads, dtype=torch.float32), leaf(heads, dtype=torch.float32), leaf(heads)
    leaves = (projected, conv_out, dt_bias, a_log, d)
    cu_seqlens = None if lengths is None else torch.tensor([0, *lengths], device=device).cumsum(0)

    def run(scan):
        hidden_states, B, C = conv_out.split([inner, groups * state, groups * state], dim=-1)
        output = scan(
            hidden_states.view(1, tokens, heads, head_dim),
            projected[..., inner + conv_dim :],
            -torch.exp(a_log),
            B.view(1, tokens, groups, state),
            C.view(1, tokens, groups, state),
            d,
            dt_bias,
            _TIME_STEP_LIMITS[1],
            cu_seqlens,
        )
        return output.detach(), torch.autograd.grad(output.pow(2).sum(), leaves)

    return run


def _scan_milliseconds(run, scan) -> float:
    for _ in range(2):
        run(scan)
    times = []
    for _ in range(_SCAN_TIMED_PASSES):
        torch.cuda.synchronize()
        start = time.perf_counter()
        run(scan)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times)


def test_the_grouped_scan_equals_copied_heads(device: torch.device, layout: str, lengths: tuple[int, ...] | None):
    """Output and every leaf gradient bit for bit, with fla's kernels and the grouped state kernels pinned to their
    first configs, so both scans tile alike."""
    tokens = _ROW_TOKENS if lengths is None else sum(lengths)
    run = _scan_on_projections(device, _SCAN_LAYOUTS[layout], tokens, lengths)
    (copied, copied_grads), (grouped, grouped_grads) = run(_copied_heads_scan), run(_grouped_heads_scan)
    assert torch.equal(grouped, copied), f"the output moved by {max_abs_rel_err(grouped, copied):.2e}"
    for index, (ours, theirs) in enumerate(zip(grouped_grads, copied_grads, strict=True)):
        assert torch.equal(ours, theirs), f"gradient {index} moved by {fro_rel_err(ours, theirs):.2e}"


def _checkpointed(block, use_reentrant: bool | None):
    """The layer's own checkpoint path, as a trainer enables it."""
    block.gradient_checkpointing = use_reentrant is not None
    if use_reentrant is not None:
        block._gradient_checkpointing_func = functools.partial(checkpoint, use_reentrant=use_reentrant)
    return block


def _loss_and_grads(
    block, hidden, use_reentrant: bool | None, **kwargs
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    block.zero_grad(set_to_none=True)
    loss = _checkpointed(block, use_reentrant)(hidden, **kwargs).float().pow(2).mean()
    loss.backward()
    return loss.detach(), {name: param.grad.clone() for name, param in block.named_parameters()}


def test_every_gc_mode_equals_no_gc(
    device: torch.device, use_reentrant: bool, lengths: tuple[int, ...] | None
) -> None:
    block = _block(device)
    tokens = _ROW_TOKENS if lengths is None else sum(lengths)
    hidden = _hidden(tokens, device).requires_grad_(True)
    kwargs = {} if lengths is None else {"seq_idx": _seq_idx(lengths, device)}
    plain_loss, plain_grads = _loss_and_grads(block, hidden, None, **kwargs)
    loss, grads = _loss_and_grads(block, hidden, use_reentrant, **kwargs)
    assert loss.isfinite() and max_abs_rel_err(loss, plain_loss) <= _GC_GRAD_REL
    for name, plain in plain_grads.items():
        assert fro_rel_err(grads[name], plain) <= _GC_GRAD_REL, name


def test_the_recompute_stays_under_its_bar(device: torch.device, tokens: int) -> None:
    """Fails the fit table this row's bar underwrites: the recompute is the family's peak layer per token."""
    block = _block(device)
    hidden = _hidden(tokens, device).requires_grad_(True)
    grads_bytes = sum(parameter.numel() * parameter.element_size() for parameter in block.parameters())
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    _loss_and_grads(block, hidden, True)
    peak = torch.cuda.max_memory_allocated(device) - base - grads_bytes
    per_token = peak / tokens / 2**20
    log(f"  recompute peak at S={tokens}: {per_token:.3f} MB/token")
    assert per_token <= _RECOMPUTE_MB_PER_TOKEN, f"{per_token} MB/token"


def _layer_milliseconds(device: torch.device, lengths: tuple[int, ...] | None) -> float:
    """One layer's reentrant forward and backward, median over a few passes after the first."""
    block = _block(device)
    tokens = _ROW_TOKENS if lengths is None else sum(lengths)
    hidden = _hidden(tokens, device).requires_grad_(True)
    kwargs = {} if lengths is None else {"seq_idx": _seq_idx(lengths, device)}
    times = []
    for _ in range(_TIMED_PASSES + 1):
        torch.cuda.synchronize()
        start = time.perf_counter()
        _loss_and_grads(block, hidden, True, **kwargs)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times[1:])


@gpu_test_main(exact_world_size=1, prefix="nemotron_mamba_mixer")
def run(ctx):
    stock_scan = nemotron_modeling.mamba2_chunk_scan
    stock_fused = nemotron_modeling.mamba2_split_conv1d_scan_combined
    apply_nemotron_h_patches()
    # As a model load does: on SM90 under a miscompiling Triton, fla's gated chunk backward runs Halo's torch kernel.
    apply_fla_launch_options()
    device = ctx.device
    checks: dict[str, bool] = {}
    record_check(checks, "the_conv_kernel_runs", lambda: test_the_conv_kernel_runs(device))
    for name, lengths in _DOCUMENTS.items():
        record_check(
            checks,
            f"a_document_equals_itself_alone[{name}]",
            functools.partial(test_a_document_equals_itself_alone, device, lengths),
        )
    record_check(
        checks,
        "upstreams_scan_refuses_the_marker",
        lambda: test_upstreams_scan_refuses_the_marker(device, stock_scan, stock_fused),
    )
    record_check(
        checks, "the_grouped_body_equals_upstreams", lambda: test_the_grouped_body_equals_upstreams(device, stock_scan)
    )
    for dt_limit in _TIME_STEP_LIMITS:
        record_check(
            checks,
            f"the_scan_inputs_equal_eager[{dt_limit}]",
            functools.partial(test_the_scan_inputs_equal_eager, device, dt_limit),
        )
    record_check(checks, "a_nan_time_step_stays_nan", functools.partial(test_a_nan_time_step_stays_nan, device))
    for use_reentrant in (True, False):
        for name, lengths in (("whole_row", None), ("documents", _DOCUMENTS["even"])):
            record_check(
                checks,
                f"every_gc_mode_equals_no_gc[reentrant={use_reentrant}-{name}]",
                functools.partial(test_every_gc_mode_equals_no_gc, device, use_reentrant, lengths),
            )
    for tokens in (_ROW_TOKENS, _LONG_ROW_TOKENS):
        record_check(
            checks,
            f"the_recompute_stays_under_its_bar[{tokens}]",
            functools.partial(test_the_recompute_stays_under_its_bar, device, tokens),
        )
    metrics = {"layer_ms[whole_row]": _layer_milliseconds(device, None)}
    metrics.update({f"layer_ms[{name}]": _layer_milliseconds(device, lengths) for name, lengths in _DOCUMENTS.items()})
    for layout, config in _SCAN_LAYOUTS.items():
        for tokens in (_ROW_TOKENS, _LONG_ROW_TOKENS):
            run = _scan_on_projections(device, config, tokens, None)
            for name, scan in (("copied", _copied_heads_scan), ("grouped", _grouped_heads_scan)):
                metrics[f"scan_ms[{layout}-{tokens}-{name}]"] = _scan_milliseconds(run, scan)
    # Last: the pin holds until teardown, and the timings above run on the tuned configs.
    pin_scan_autotune_first_fit(ctx)
    for layout in _SCAN_LAYOUTS:
        for name, lengths in (("whole_row", None), ("documents", _DOCUMENTS["skewed"])):
            record_check(
                checks,
                f"the_grouped_scan_equals_copied_heads[{layout}-{name}]",
                functools.partial(test_the_grouped_scan_equals_copied_heads, device, layout, lengths),
            )
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
