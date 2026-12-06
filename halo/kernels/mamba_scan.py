"""Fused Triton Mamba-2 SSD chunk scan backed by ``fla.ops.chunk_simple_gla``. Runs bf16/fp16 CUDA scans on tensor
cores with fp32 state accumulation and native ``cu_seqlens`` document isolation. The scan's inputs (time step, value
and decay) come from one Triton kernel each way, and every kernel is pre-warmed at model load so no rank compiles or
autotunes mid-run."""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as libdevice
from fla.ops.simple_gla import chunk_simple_gla

from halo.hardware import is_hopper_gpu

logger = logging.getLogger(__name__)

_HALF_DTYPES = (torch.bfloat16, torch.float16)
# Triton >= 3.4.0 and < 3.7.1 miscompiles FLA's gated chunk_bwd_dqkwg kernel on Hopper (SM90).
_HOPPER_BUG_MIN = (3, 4, 0)
_HOPPER_BUG_MAX = (3, 7, 1)
_WARM_TOKENS = 128
# The Mamba-2 mixer attributes that fix the scan's shapes and the projection layout the input kernels read.
_MIXER_DIMS = ("num_heads", "head_dim", "ssm_state_size", "intermediate_size", "conv_dim")
# Rows and heads per program of the scan-input kernels; a program holds BLOCK_ROWS x BLOCK_HEADS x head_dim values.
_BLOCK_ROWS = 16
_BLOCK_HEADS = 8


def _triton_version() -> tuple[int, int, int]:
    parts = triton.__version__.split("+")[0].split(".")
    return tuple(int(part) for part in parts[:3])


def supports_fla_mamba_scan() -> bool:
    """Whether this CUDA stack runs FLA's gated ``chunk_simple_gla`` forward and backward accurately."""
    if not torch.cuda.is_available():
        return False
    return not (is_hopper_gpu() and _HOPPER_BUG_MIN <= _triton_version() < _HOPPER_BUG_MAX)


@triton.jit
def _time_step(dt_ptr, bias_ptr, rows, heads, mask, stride_dt_row, H, lo, hi, SOFTPLUS: tl.constexpr):
    """Upstream's time-step chain in the storage dtype of ``dt``, rounded after each op as eager rounds: the bias add,
    softplus and the clamp. Returns the pre-softplus, pre-clamp and clamped values in fp32."""
    dtype = dt_ptr.dtype.element_ty
    raw = tl.load(dt_ptr + rows[:, None] * stride_dt_row + heads[None, :], mask=mask, other=0.0).to(tl.float32)
    bias = tl.load(bias_ptr + heads, mask=heads < H, other=0.0).to(dtype).to(tl.float32)
    pre = (raw + bias[None, :]).to(dtype).to(tl.float32)
    soft = pre
    if SOFTPLUS:
        # torch's softplus returns its input above 20 (beta 1).
        soft = tl.where(pre > 20.0, pre, libdevice.log1p(libdevice.exp(pre))).to(dtype).to(tl.float32)
    clamped = tl.minimum(tl.maximum(soft, lo), hi)
    # torch's clamp keeps a NaN, where Triton's minimum and maximum return the other operand.
    step = tl.where(soft != soft, soft, clamped).to(dtype).to(tl.float32)
    return pre, soft, step


@triton.jit(do_not_specialize=["R"])
def _scan_inputs_fwd_kernel(
    x_ptr,
    dt_ptr,
    bias_ptr,
    a_ptr,
    d_ptr,
    v_ptr,
    g_ptr,
    res_ptr,
    R,
    H,
    P,
    stride_x_row,
    stride_x_head,
    stride_dt_row,
    lo,
    hi,
    SOFTPLUS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    rows = (tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)).to(tl.int64)
    heads = tl.program_id(1) * BLOCK_HEADS + tl.arange(0, BLOCK_HEADS)
    cols = tl.arange(0, BLOCK_P)
    row_head = (rows[:, None] < R) & (heads[None, :] < H)
    _, _, step = _time_step(dt_ptr, bias_ptr, rows, heads, row_head, stride_dt_row, H, lo, hi, SOFTPLUS)
    a = tl.load(a_ptr + heads, mask=heads < H, other=0.0).to(tl.float32)
    tl.store(g_ptr + rows[:, None] * H + heads[None, :], a[None, :] * step, mask=row_head)
    mask = row_head[:, :, None] & (cols[None, None, :] < P)
    x_offsets = rows[:, None, None] * stride_x_row + heads[None, :, None] * stride_x_head + cols[None, None, :]
    x = tl.load(x_ptr + x_offsets, mask=mask, other=0.0).to(tl.float32)
    dense = (rows[:, None, None] * H + heads[None, :, None]) * P + cols[None, None, :]
    tl.store(v_ptr + dense, (x * step[:, :, None]).to(v_ptr.dtype.element_ty), mask=mask)
    d = tl.load(d_ptr + heads, mask=heads < H, other=0.0).to(tl.float32)
    tl.store(res_ptr + dense, d[None, :, None] * x, mask=mask)


@triton.jit(do_not_specialize=["R"])
def _scan_inputs_bwd_kernel(
    x_ptr,
    dt_ptr,
    bias_ptr,
    a_ptr,
    d_ptr,
    dv_ptr,
    dg_ptr,
    dres_ptr,
    dx_ptr,
    ddt_ptr,
    da_partial_ptr,
    dbias_partial_ptr,
    dd_partial_ptr,
    R,
    H,
    P,
    stride_x_row,
    stride_x_head,
    stride_dt_row,
    lo,
    hi,
    SOFTPLUS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    dtype = dt_ptr.dtype.element_ty
    rows = (tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)).to(tl.int64)
    heads = tl.program_id(1) * BLOCK_HEADS + tl.arange(0, BLOCK_HEADS)
    cols = tl.arange(0, BLOCK_P)
    row_head = (rows[:, None] < R) & (heads[None, :] < H)
    pre, soft, step = _time_step(dt_ptr, bias_ptr, rows, heads, row_head, stride_dt_row, H, lo, hi, SOFTPLUS)
    mask = row_head[:, :, None] & (cols[None, None, :] < P)
    x_offsets = rows[:, None, None] * stride_x_row + heads[None, :, None] * stride_x_head + cols[None, None, :]
    x = tl.load(x_ptr + x_offsets, mask=mask, other=0.0).to(tl.float32)
    dense = (rows[:, None, None] * H + heads[None, :, None]) * P + cols[None, None, :]
    dv = tl.load(dv_ptr + dense, mask=mask, other=0.0).to(tl.float32)
    dres = tl.load(dres_ptr + dense, mask=mask, other=0.0)
    d = tl.load(d_ptr + heads, mask=heads < H, other=0.0).to(tl.float32)
    # x's two uses sum in fp32 before the one rounding to its dtype, as eager's fp32 copy of x sums them.
    dx = dv * step[:, :, None] + dres * d[None, :, None]
    tl.store(dx_ptr + dense, dx.to(dx_ptr.dtype.element_ty), mask=mask)
    dg = tl.load(dg_ptr + rows[:, None] * H + heads[None, :], mask=row_head, other=0.0)
    a = tl.load(a_ptr + heads, mask=heads < H, other=0.0).to(tl.float32)
    # The fp32 time step's two uses sum in fp32, then its cast back to the storage dtype rounds once.
    d_step = (tl.sum(dv * x, axis=2) + dg * a[None, :]).to(dtype).to(tl.float32)
    # torch's clamp backward compares the input with each limit cast to the input's dtype.
    lo_kept, hi_kept = lo.to(dtype).to(tl.float32), hi.to(dtype).to(tl.float32)
    d_soft = tl.where((soft >= lo_kept) & (soft <= hi_kept), d_step, 0.0)
    d_pre = d_soft
    if SOFTPLUS:
        z = libdevice.exp(pre)
        d_pre = tl.where(pre > 20.0, d_soft, tl.math.div_rn(d_soft * z, z + 1.0)).to(dtype).to(tl.float32)
    tl.store(ddt_ptr + rows[:, None] * H + heads[None, :], d_pre.to(dtype), mask=row_head)
    partial = tl.program_id(0) * H + heads
    tl.store(da_partial_ptr + partial, tl.sum(tl.where(row_head, dg * step, 0.0), axis=0), mask=heads < H)
    tl.store(dbias_partial_ptr + partial, tl.sum(tl.where(row_head, d_pre, 0.0), axis=0), mask=heads < H)
    tl.store(dd_partial_ptr + partial, tl.sum(tl.sum(dres * x, axis=2), axis=0), mask=heads < H)


def _flat_rows(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor`` with batch and length merged, a view where the layout allows, unit stride on the last axis."""
    rows = tensor.flatten(0, 1)
    return rows if rows.stride(-1) == 1 else rows.contiguous()


class _ScanInputs(torch.autograd.Function):
    """``v = x * step``, ``g = A * step`` and the fp32 skip term ``D * x``, with ``step = clamp(softplus(dt + dt_bias))``
    rounded as eager rounds, in one kernel each way. ``x`` and ``dt`` may be strided views of the mixer's projections."""

    @staticmethod
    def forward(ctx, hidden_states, dt, dt_bias, A, D, dt_softplus: bool, dt_limit: tuple[float, float]):
        batch, length, heads, head_dim = hidden_states.shape
        x, step = _flat_rows(hidden_states), _flat_rows(dt)
        rows = x.shape[0]
        v = torch.empty((rows, heads, head_dim), device=x.device, dtype=x.dtype)
        g = torch.empty((rows, heads), device=x.device, dtype=torch.float32)
        residual = torch.empty((rows, heads, head_dim), device=x.device, dtype=torch.float32)
        grid = (triton.cdiv(rows, _BLOCK_ROWS), triton.cdiv(heads, _BLOCK_HEADS))
        _scan_inputs_fwd_kernel[grid](
            x,
            step,
            dt_bias,
            A,
            D,
            v,
            g,
            residual,
            rows,
            heads,
            head_dim,
            x.stride(0),
            x.stride(1),
            step.stride(0),
            float(dt_limit[0]),
            float(dt_limit[1]),
            SOFTPLUS=dt_softplus,
            BLOCK_ROWS=_BLOCK_ROWS,
            BLOCK_HEADS=_BLOCK_HEADS,
            BLOCK_P=triton.next_power_of_2(head_dim),
        )
        ctx.save_for_backward(x, step, dt_bias, A, D)
        ctx.shapes = (hidden_states.shape, dt.shape)
        ctx.dt_softplus, ctx.dt_limit = dt_softplus, dt_limit
        return (
            v.view(batch, length, heads, head_dim),
            g.view(batch, length, heads),
            residual.view(batch, length, heads, head_dim),
        )

    @staticmethod
    def backward(ctx, dv, dg, d_residual):
        x, step, dt_bias, A, D = ctx.saved_tensors
        x_shape, dt_shape = ctx.shapes
        rows, heads, head_dim = x.shape
        dv = torch.zeros_like(x) if dv is None else dv.reshape(rows, heads, head_dim).contiguous()
        dg = (
            torch.zeros((rows, heads), device=x.device, dtype=torch.float32)
            if dg is None
            else dg.reshape(rows, heads).float().contiguous()
        )
        d_residual = (
            torch.zeros((rows, heads, head_dim), device=x.device, dtype=torch.float32)
            if d_residual is None
            else d_residual.reshape(rows, heads, head_dim).float().contiguous()
        )
        dx = torch.empty((rows, heads, head_dim), device=x.device, dtype=x.dtype)
        d_dt = torch.empty((rows, heads), device=x.device, dtype=step.dtype)
        programs = triton.cdiv(rows, _BLOCK_ROWS)
        da_partial = torch.empty((programs, heads), device=x.device, dtype=torch.float32)
        dbias_partial = torch.empty((programs, heads), device=x.device, dtype=torch.float32)
        dd_partial = torch.empty((programs, heads), device=x.device, dtype=torch.float32)
        _scan_inputs_bwd_kernel[(programs, triton.cdiv(heads, _BLOCK_HEADS))](
            x,
            step,
            dt_bias,
            A,
            D,
            dv,
            dg,
            d_residual,
            dx,
            d_dt,
            da_partial,
            dbias_partial,
            dd_partial,
            rows,
            heads,
            head_dim,
            x.stride(0),
            x.stride(1),
            step.stride(0),
            float(ctx.dt_limit[0]),
            float(ctx.dt_limit[1]),
            SOFTPLUS=ctx.dt_softplus,
            BLOCK_ROWS=_BLOCK_ROWS,
            BLOCK_HEADS=_BLOCK_HEADS,
            BLOCK_P=triton.next_power_of_2(head_dim),
            # Eager rounds each product before a sum; a fused multiply-add would not.
            enable_fp_fusion=False,
        )
        # Eager adds the bias in dt's dtype, so its gradient rounds to that dtype once.
        d_bias = dbias_partial.sum(0).to(step.dtype).to(dt_bias.dtype)
        d_a = da_partial.sum(0).to(A.dtype)
        d_d = dd_partial.sum(0).to(D.dtype)
        return dx.view(x_shape), d_dt.view(dt_shape), d_bias, d_a, d_d, None, None


def mamba_chunk_scan_fla(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_states: torch.Tensor | None,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    return_final_states: bool,
    *,
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_cpu: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Mamba-2 SSD chunk scan via ``fla.ops.chunk_simple_gla`` with ``state_v_first=True``.

    Returns ``(output_fp32, final_state_or_none)`` matching ``_grouped_chunk_scan``'s shapes and dtype contract.
    """
    batch, length, heads, head_dim = hidden_states.shape
    groups = B.shape[2]
    heads_per_group = heads // groups
    scan_dtype = hidden_states.dtype

    v, g, residual = _ScanInputs.apply(hidden_states, dt, dt_bias, A.float(), D, dt_softplus, dt_limit)
    k = B.repeat_interleave(heads_per_group, dim=2).to(scan_dtype) if heads_per_group > 1 else B.to(scan_dtype)
    q = C.repeat_interleave(heads_per_group, dim=2).to(scan_dtype) if heads_per_group > 1 else C.to(scan_dtype)
    init = (
        None
        if initial_states is None
        else initial_states.to(dtype=torch.float32, device=hidden_states.device).contiguous()
    )

    if cu_seqlens is not None and batch > 1:
        q = q.reshape(1, batch * length, heads, -1)
        k = k.reshape(1, batch * length, heads, -1)
        v = v.reshape(1, batch * length, heads, head_dim)
        g = g.reshape(1, batch * length, heads)

    out, final_state = chunk_simple_gla(
        q=q,
        k=k,
        v=v,
        g=g,
        scale=1.0,
        initial_state=init,
        output_final_state=return_final_states,
        state_v_first=True,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
    )
    if cu_seqlens is not None and batch > 1:
        out = out.reshape(batch, length, heads, head_dim)
    output = out.float() + residual
    return output, final_state


def _cuda_mamba_mixers(model: torch.nn.Module) -> list[torch.nn.Module]:
    """One Mamba-2 mixer with a grouped gated norm per distinct shape, projection layout and device on CUDA."""
    mixers: dict[tuple, torch.nn.Module] = {}
    for module in model.modules():
        if not all(hasattr(module, name) for name in ("A_log", "D", "dt_bias", "time_step_limit")):
            continue
        dims = tuple(getattr(module, name, None) for name in _MIXER_DIMS)
        norm = getattr(module, "norm", None)
        if not (all(isinstance(dim, int) for dim in dims) and isinstance(getattr(norm, "group_size", None), int)):
            continue
        if not isinstance(getattr(norm, "weight", None), torch.Tensor) or module.dt_bias.device.type != "cuda":
            continue
        mixers.setdefault((*dims, module.dt_bias.device), module)
    return list(mixers.values())


def _warm_fla_scan(mixer: torch.nn.Module, dtype: torch.dtype) -> None:
    device = mixer.dt_bias.device
    cu_cpu = torch.tensor([0, _WARM_TOKENS // 2, _WARM_TOKENS], dtype=torch.int64)
    cu_dev = cu_cpu.to(device=device)
    for cu_seqlens, cu_seqlens_cpu in ((None, None), (cu_dev, cu_cpu)):
        q = torch.zeros(
            1, _WARM_TOKENS, mixer.num_heads, mixer.ssm_state_size, device=device, dtype=dtype, requires_grad=True
        )
        k = torch.zeros_like(q, requires_grad=True)
        v = torch.zeros(
            1, _WARM_TOKENS, mixer.num_heads, mixer.head_dim, device=device, dtype=dtype, requires_grad=True
        )
        g = torch.zeros(1, _WARM_TOKENS, mixer.num_heads, device=device, dtype=torch.float32, requires_grad=True)
        out, _ = chunk_simple_gla(
            q=q,
            k=k,
            v=v,
            g=g,
            scale=1.0,
            output_final_state=False,
            state_v_first=True,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
        )
        out.sum().backward()


def _gated_norm_warm_rows(mixer: torch.nn.Module) -> tuple[int, ...]:
    """Row counts that give fla's grouped norm backward each of the three rows-per-program values Triton specializes:
    1, a multiple of 16, and any other. Its grid, from fla's layer_norm_bwd: ``ns`` programs of ``ceil(rows / ns)``."""
    group_size = mixer.norm.group_size
    block = min(16384, triton.next_power_of_2(group_size))
    warps_per_program = max(block // 256, 1)
    sms = torch.cuda.get_device_properties(mixer.dt_bias.device).multi_processor_count
    ns = -(-sms * -(-4 // min(warps_per_program, 8)) // (mixer.intermediate_size // group_size))
    return 1, 3 * ns, 16 * ns


def _warm_scan_inputs_and_norm(mixer: torch.nn.Module, dtype: torch.dtype) -> None:
    """The scan-input kernels on views laid out as the mixer's projections, since Triton specializes on their strides,
    and the mixer's gated norm, both forward and backward. The parameters are cast to ``dtype``, as FSDP2's mixed
    precision casts them in the run, and are detached, so no parameter's gradient grows."""
    device, heads, inner = mixer.dt_bias.device, mixer.num_heads, mixer.intermediate_size
    projected = torch.zeros(
        1, _WARM_TOKENS, inner + mixer.conv_dim + heads, device=device, dtype=dtype, requires_grad=True
    )
    dt = projected[..., inner + mixer.conv_dim :]
    conv_out = torch.zeros(1, _WARM_TOKENS, mixer.conv_dim, device=device, dtype=dtype, requires_grad=True)
    hidden_states = conv_out[..., :inner].view(1, _WARM_TOKENS, heads, mixer.head_dim)
    A = -torch.exp(mixer.A_log.detach().to(dtype).float())
    dt_bias, D = mixer.dt_bias.detach().to(dtype), mixer.D.detach().to(dtype)
    v, g, residual = _ScanInputs.apply(hidden_states, dt, dt_bias, A, D, True, tuple(mixer.time_step_limit))
    torch.autograd.grad(v.float().sum() + g.sum() + residual.sum(), (conv_out, projected))
    weight = {"weight": mixer.norm.weight.detach().to(dtype)}
    for rows in _gated_norm_warm_rows(mixer):
        scan_output = torch.zeros(1, rows, inner, device=device, dtype=torch.float32, requires_grad=True)
        gate = torch.zeros(1, rows, inner, device=device, dtype=dtype, requires_grad=True)
        normed = torch.func.functional_call(mixer.norm, weight, (scan_output, gate))
        torch.autograd.grad(normed.sum(), (scan_output, gate))


def warm_mamba_scan_kernels(model: torch.nn.Module, *, dtype: torch.dtype) -> None:
    """Compile and autotune FLA's dense and varlen Mamba-2 scan kernels, the scan-input kernels and the gated norm for
    each Mamba-2 mixer layout on CUDA. Rank-local; the caller fences it across ranks."""
    if dtype not in _HALF_DTYPES or not supports_fla_mamba_scan():
        return
    mixers = _cuda_mamba_mixers(model)
    if not mixers:
        return
    with torch.autocast("cuda", enabled=False):
        for mixer in mixers:
            _warm_fla_scan(mixer, dtype)
            _warm_scan_inputs_and_norm(mixer, dtype)
    logger.info(f"Warmed the Mamba-2 scan, its input kernels and gated norm for {len(mixers)} mixer layout(s)")
