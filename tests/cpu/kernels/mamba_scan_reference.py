"""The grouped Mamba-2 scan against fla's ``chunk_simple_gla`` on per-head copies of ``q`` and ``k``, under
``TRITON_INTERPRET=1`` set before Triton is imported. Both paths run every autotuned kernel on its first config, so
the two must agree bit for bit. The interpreter has no bf16 scalar, so the inputs are fp32."""

import builtins
from types import SimpleNamespace

import numpy as np
import torch
import triton.language as tl
from fla.ops.common import chunk_h as fla_chunk_h
from fla.ops.simple_gla import chunk_simple_gla
from triton.runtime.interpreter import TensorHandle

from halo.kernels import mamba_scan
from halo.kernels.fla_launch import triton_autotuner
from tests.common.fla_autotune import pin_fla_autotune_first_fit

_SEED = 1234
# (batch, tokens, groups, heads, cu_seqlens or None): chunks that end mid-row, one or two heads per group, documents.
CASES = (
    (2, 150, 2, 4, None),
    (1, 150, 2, 2, None),
    (1, 200, 2, 4, (0, 70, 150, 200)),
)
_KEY_DIM, _VALUE_DIM = 32, 16


def _interpreted_range(*bounds):
    """``range`` yielding interpreter scalars: the state kernels cast their loop index (``i_t.to(tl.int64)``), which a
    plain int the interpreter's own ``range`` yields cannot take."""
    for index in builtins.range(*(int(bound) for bound in bounds)):
        yield tl.core.tensor(TensorHandle(np.array([index], dtype=np.int32), tl.int32), tl.int32)


def pin_scan_autotune_first_fit(ctx) -> None:
    """Run fla's kernels and the grouped state kernels on their first autotune configs until ``ctx`` tears down, so
    the grouped scan and fla's on per-head copies tile alike."""
    pin_fla_autotune_first_fit(ctx)
    tuners = [
        triton_autotuner(kernel)
        for kernel in (mamba_scan._grouped_state_fwd_kernel, mamba_scan._grouped_state_bwd_kernel)
    ]
    saved = [(tuner, tuner.configs, tuner.cache) for tuner in tuners]
    for tuner in tuners:
        tuner.configs, tuner.cache = tuner.configs[:1], {}

    def restore() -> None:
        for tuner, configs, cache in saved:
            tuner.configs, tuner.cache = configs, cache

    ctx.on_teardown(restore)


def _leaves(batch: int, tokens: int, groups: int, heads: int, sequences: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(_SEED)

    def leaf(*shape, scale=1.0):
        return (torch.randn(*shape, generator=generator) * scale).requires_grad_(True)

    return {
        "q": leaf(batch, tokens, groups, _KEY_DIM, scale=0.3),
        "k": leaf(batch, tokens, groups, _KEY_DIM, scale=0.3),
        "v": leaf(batch, tokens, heads, _VALUE_DIM),
        # A decay in (-0.5, 0], as A * dt gives one.
        "g": (-0.5 * torch.rand(batch, tokens, heads, generator=generator)).requires_grad_(True),
        "h0": leaf(sequences, heads, _VALUE_DIM, _KEY_DIM),
    }


def _loss_and_grads(scan, leaves: dict[str, torch.Tensor]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    generator = torch.Generator().manual_seed(_SEED + 1)
    out, final_state = scan(**leaves)
    loss = (out.float() * torch.randn(out.shape, generator=generator)).sum()
    loss = loss + (final_state * torch.randn(final_state.shape, generator=generator)).sum()
    grads = torch.autograd.grad(loss, list(leaves.values()))
    return [out.detach(), final_state.detach()], list(grads)


def grouped_scan_mismatches() -> list[str]:
    """One finding per output or gradient of the grouped scan that differs from fla's on per-head copies."""
    for module in (fla_chunk_h, mamba_scan):
        module.range = _interpreted_range
    pin_scan_autotune_first_fit(SimpleNamespace(on_teardown=lambda restore: None))
    findings = []
    for batch, tokens, groups, heads, bounds in CASES:
        cu_seqlens_cpu = None if bounds is None else torch.tensor(bounds, dtype=torch.int64)
        sequences = batch if bounds is None else len(bounds) - 1
        leaves = _leaves(batch, tokens, groups, heads, sequences)

        def copied(q, k, v, g, h0):
            return chunk_simple_gla(
                q=q.repeat_interleave(heads // groups, dim=2),
                k=k.repeat_interleave(heads // groups, dim=2),
                v=v,
                g=g,
                scale=1.0,
                initial_state=h0,
                output_final_state=True,
                state_v_first=True,
                cu_seqlens=cu_seqlens_cpu,
                cu_seqlens_cpu=cu_seqlens_cpu,
            )

        def grouped(q, k, v, g, h0):
            return mamba_scan._GroupedChunkScan.apply(q, k, v, g, h0, True, cu_seqlens_cpu, cu_seqlens_cpu)

        (expected, expected_grads), (actual, actual_grads) = (
            _loss_and_grads(copied, leaves),
            _loss_and_grads(grouped, leaves),
        )
        names = ["out", "final_state", *(f"d{name}" for name in leaves)]
        for name, want, got in zip(names, expected + expected_grads, actual + actual_grads, strict=True):
            if got.shape != want.shape or not torch.equal(got, want):
                moved = (got.float() - want.float()).abs().max().item() if got.shape == want.shape else "shape"
                findings.append(f"{(batch, tokens, groups, heads, bounds)} {name}: {moved}")
    return findings
