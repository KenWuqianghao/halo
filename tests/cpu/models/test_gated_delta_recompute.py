"""Halo's training gated delta rule against fla's, with fla's building blocks replaced by deterministic stand-ins that
log their calls: a plain call launches what fla launches, a reentrant checkpoint's recompute what fla launches less the
two backward calls that rebuild ``w``, ``h`` and ``v_new`` from the forward's own inputs, and the outputs and gradients
are fla's in both checkpoint modes."""

import pytest
import torch
import torch.utils.checkpoint
from fla import backends as fla_backends
from fla.ops.gated_delta_rule import chunk as fla_chunk

from halo.models import gated_delta_recompute
from halo.models.gated_delta_recompute import (
    RecomputeGatedDeltaRuleBackend,
    RecomputeGatedDeltaRuleFunction,
    register_recompute_gated_delta_rule,
)

HEADS, VALUE_HEADS, WIDTH, TOKENS = 2, 4, 8, 128
REBUILDS = ("recompute_w_u_fwd", "chunk_gated_delta_rule_fwd_h")
SCALE = WIDTH**-0.5


def _per_value_head(x: torch.Tensor) -> torch.Tensor:
    return x.repeat_interleave(VALUE_HEADS // HEADS, dim=2)


def _per_key_head(x: torch.Tensor) -> torch.Tensor:
    return x.unflatten(2, (HEADS, VALUE_HEADS // HEADS)).sum(3)


def _stand_ins(calls: list) -> dict:
    """fla's building blocks by the names both callers read, each logging its name and arguments. ``recompute_w_u_fwd``
    returns what the intra-chunk forward returns for the same inputs, as fla's own does."""

    def log(name, **arguments):
        calls.append(
            (
                name,
                {key: value.detach().clone() if torch.is_tensor(value) else value for key, value in arguments.items()},
            )
        )

    def l2norm_fwd(x):
        log("l2norm_fwd", x=x)
        return x * 0.5 + 1, x.sum(-1)

    def l2norm_bwd(x, rstd, dy):
        log("l2norm_bwd", x=x, rstd=rstd, dy=dy)
        return dy * 2 + x + rstd[..., None]

    def chunk_local_cumsum(g, chunk_size, reverse=False, scale=None, cu_seqlens=None, chunk_indices=None):
        log("chunk_local_cumsum", g=g, chunk_size=chunk_size, reverse=reverse, scale=scale)
        out = g.flip(1).cumsum(1).flip(1) if reverse else g.cumsum(1)
        return out if scale is None else out * scale

    def chunk_gated_delta_rule_fwd_intra(k, v, g, beta, cu_seqlens=None, chunk_size=64, chunk_indices=None):
        log("chunk_gated_delta_rule_fwd_intra", k=k, v=v, g=g, beta=beta, chunk_size=chunk_size)
        return _per_value_head(k) + g[..., None], v + beta[..., None], beta[..., None].expand(*beta.shape, chunk_size)

    def recompute_w_u_fwd(k, v, beta, A, g=None, cu_seqlens=None, chunk_indices=None):
        log("recompute_w_u_fwd", k=k, v=v, beta=beta, A=A, g=g)
        return _per_value_head(k) + g[..., None], v + A[..., :1]

    def chunk_gated_delta_rule_fwd_h(
        k, w, u, g=None, initial_state=None, output_final_state=False, chunk_size=64, state_v_first=False, **kwargs
    ):
        log(
            "chunk_gated_delta_rule_fwd_h",
            k=k,
            w=w,
            u=u,
            g=g,
            initial_state=initial_state,
            output_final_state=output_final_state,
            chunk_size=chunk_size,
            state_v_first=state_v_first,
        )
        return w.cumsum(1) * 0.25, u - w, None

    def chunk_fwd_o(q, k, v, h, g=None, scale=None, state_v_first=False, cu_seqlens=None, chunk_size=64, **kwargs):
        log("chunk_fwd_o", q=q, k=k, v=v, h=h, g=g, scale=scale, chunk_size=chunk_size)
        return (v + h) * scale + _per_value_head(q) * g[..., None]

    def chunk_bwd_dv_local(q, k, do, g=None, scale=None, cu_seqlens=None, chunk_size=64, chunk_indices=None):
        log("chunk_bwd_dv_local", q=q, k=k, do=do, g=g, scale=scale)
        return do * scale + _per_value_head(k)

    def chunk_gated_delta_rule_bwd_dhu(q, k, w, do, dv, g=None, h0=None, dht=None, scale=None, **kwargs):
        log("chunk_gated_delta_rule_bwd_dhu", q=q, k=k, w=w, do=do, dv=dv, g=g, h0=h0, dht=dht, scale=scale)
        return do + w, None, dv + g[..., None]

    def chunk_bwd_dqkwg(q, k, v, do, h, dh, w=None, g=None, dv=None, scale=None, **kwargs):
        log("chunk_bwd_dqkwg", q=q, k=k, v=v, do=do, h=h, dh=dh, w=w, g=g, dv=dv, scale=scale)
        return _per_key_head(do * h), _per_key_head(dh * v), dv * w, (do * v).sum(-1)

    def prepare_wy_repr_bwd(k, v, beta, g, A, dw, du, cu_seqlens=None, chunk_indices=None):
        log("prepare_wy_repr_bwd", k=k, v=v, beta=beta, g=g, A=A, dw=dw, du=du)
        return _per_key_head(dw) * 0.5 + k, du + v, beta * A[..., 0] + dw.sum(-1), g * 3

    return {
        function.__name__: function
        for function in (
            l2norm_fwd,
            l2norm_bwd,
            chunk_local_cumsum,
            chunk_gated_delta_rule_fwd_intra,
            recompute_w_u_fwd,
            chunk_gated_delta_rule_fwd_h,
            chunk_fwd_o,
            chunk_bwd_dv_local,
            chunk_gated_delta_rule_bwd_dhu,
            chunk_bwd_dqkwg,
            prepare_wy_repr_bwd,
        )
    }


@pytest.fixture
def calls(monkeypatch) -> list:
    log: list = []
    for name, function in _stand_ins(log).items():
        monkeypatch.setattr(fla_chunk, name, function)
        monkeypatch.setattr(gated_delta_recompute, name, function)
    return log


def _leaves(batch: int = 1) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(0)
    shapes = {
        "q": (batch, TOKENS, HEADS, WIDTH),
        "k": (batch, TOKENS, HEADS, WIDTH),
        "v": (batch, TOKENS, VALUE_HEADS, WIDTH),
        "g": (batch, TOKENS, VALUE_HEADS),
        "beta": (batch, TOKENS, VALUE_HEADS),
    }
    return {name: torch.randn(*shape, generator=gen).requires_grad_() for name, shape in shapes.items()}


def _grads(leaves: dict, out: torch.Tensor) -> dict[str, torch.Tensor]:
    weight = torch.linspace(-1, 1, out.numel()).view_as(out)
    (out * weight).sum().backward()
    return {"o": out.detach(), **{f"d{name}": leaf.grad for name, leaf in leaves.items()}}


def _assert_same_calls(got: list, want: list) -> None:
    assert [name for name, _ in got] == [name for name, _ in want]
    for (name, have), (_, expected) in zip(got, want, strict=True):
        assert have.keys() == expected.keys(), name
        for key, value in expected.items():
            same = torch.equal(have[key], value) if torch.is_tensor(value) else have[key] == value
            assert same, f"{name}: argument {key} differs"


def _fla_run(leaves: dict, calls: list) -> tuple[dict, list, list]:
    """fla's own function: its results, and its forward's and backward's calls."""
    out, _ = fla_chunk.ChunkGatedDeltaRuleFunction.apply(
        *leaves.values(), SCALE, None, False, False, None, None, None, True, False, None, None, False, False, None, 64
    )
    forward = list(calls)
    result = _grads(leaves, out)
    backward = calls[len(forward) :]
    calls.clear()
    return result, forward, backward


def _fresh(leaves: dict) -> dict:
    return {name: leaf.detach().clone().requires_grad_() for name, leaf in leaves.items()}


def _apply(q, k, v, g, beta):
    return RecomputeGatedDeltaRuleFunction.apply(q, k, v, g, beta, SCALE, None, None, None, True)


def test_a_plain_call_launches_flas_kernels(calls):
    leaves = _leaves()
    expected, fla_forward, fla_backward = _fla_run(leaves, calls)
    got = _grads(leaves := _fresh(leaves), _apply(*leaves.values()))
    _assert_same_calls(calls, fla_forward + fla_backward)
    for name, want in expected.items():
        assert torch.equal(got[name], want), f"{name} differs from fla's"


def test_a_recompute_keeps_what_flas_backward_rebuilds(calls):
    leaves = _leaves()
    expected, fla_forward, fla_backward = _fla_run(leaves, calls)
    leaves = _fresh(leaves)
    got = _grads(leaves, torch.utils.checkpoint.checkpoint(_apply, *leaves.values(), use_reentrant=True))
    passes = len(fla_forward)
    _assert_same_calls(calls[:passes], fla_forward)
    _assert_same_calls(calls[passes : 2 * passes], fla_forward)
    rebuilds = [call for call in fla_backward if call[0] in REBUILDS]
    assert [name for name, _ in rebuilds] == list(REBUILDS), "fla's backward no longer rebuilds w, u and h"
    _assert_same_calls(calls[2 * passes :], [call for call in fla_backward if call[0] not in REBUILDS])
    by_name = dict(fla_forward)
    for name in ("k", "v", "beta", "g"):
        same = torch.equal(rebuilds[0][1][name], by_name["chunk_gated_delta_rule_fwd_intra"][name])
        assert same, f"fla rebuilds w and u from another {name} than its forward's"
    _assert_same_calls([rebuilds[1]], [("chunk_gated_delta_rule_fwd_h", by_name["chunk_gated_delta_rule_fwd_h"])])
    for name, want in expected.items():
        assert torch.equal(got[name], want), f"{name} differs from fla's"


def _layer(q, k, v, g, beta):
    return fla_chunk.chunk_gated_delta_rule(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)[0]


# (calls the backend takes, forward_h launches, recompute_w_u launches) per checkpoint mode: a reentrant checkpoint's
# first pass runs under no_grad and stays fla's; a non-reentrant one's backward runs its first pass's nodes.
@pytest.mark.parametrize(
    ("use_reentrant", "taken_calls", "h_launches", "w_u_launches"), [(True, 1, 2, 0), (False, 2, 3, 1)]
)
def test_checkpointed_runs_through_dispatch_match_fla(
    calls, monkeypatch, use_reentrant, taken_calls, h_launches, w_u_launches
):
    registry = fla_backends._get_operation_registry("gated_delta_rule")
    monkeypatch.setattr(registry, "_backends", dict(registry._backends))
    leaves = _leaves()
    expected = _grads(leaves, _layer(*leaves.values()))
    register_recompute_gated_delta_rule()
    taken = []
    original = RecomputeGatedDeltaRuleBackend.chunk_gated_delta_rule
    monkeypatch.setattr(
        RecomputeGatedDeltaRuleBackend,
        "chunk_gated_delta_rule",
        lambda self, *args, **kwargs: taken.append(1) or original(self, *args, **kwargs),
    )
    with torch.no_grad():
        _layer(*leaves.values())
    assert taken == [], "a no_grad call left fla's function"
    calls.clear()
    leaves = _fresh(leaves)
    got = _grads(leaves, torch.utils.checkpoint.checkpoint(_layer, *leaves.values(), use_reentrant=use_reentrant))
    launched = [name for name, _ in calls]
    assert (len(taken), launched.count("chunk_gated_delta_rule_fwd_h"), launched.count("recompute_w_u_fwd")) == (
        taken_calls,
        h_launches,
        w_u_launches,
    )
    for name, want in expected.items():
        assert torch.equal(got[name], want), f"{name}: the checkpointed run differs from fla's"


@pytest.mark.parametrize(
    "call",
    [
        {"initial_state": torch.zeros(1, VALUE_HEADS, WIDTH, WIDTH)},
        {"output_final_state": True},
        {"use_beta_sigmoid_in_kernel": True},
        {"state_v_first": True},
        {"cp_context": object()},
        {"use_gate_in_kernel": False},
        {"chunk_size": 32},
        {"cu_seqlens": torch.tensor([0, 64, TOKENS]), "batch": 2},
    ],
    ids=[
        "initial_state",
        "final_state",
        "beta_sigmoid",
        "state_v_first",
        "cp_context",
        "gate_in_kernel",
        "chunk_size",
        "batched_cu_seqlens",
    ],
)
def test_a_call_it_does_not_implement_stays_flas(call):
    call = dict(call)
    leaves = _leaves(call.pop("batch", 1))
    backend = RecomputeGatedDeltaRuleBackend()
    assert backend.chunk_gated_delta_rule_verifier(*leaves.values(), **call)[0] is False
    assert backend.chunk_gated_delta_rule_verifier(*leaves.values()) == (True, None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
