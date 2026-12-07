"""The far block of an Inkling 2 full layer: which keys it owns, and the joint softmax the flash backward must see."""

from __future__ import annotations

import pytest
import torch

from halo.models.attention import inkling2_far_flash as far_flash
from halo.models.attention.inkling2_far_flash import (
    dense_far_geometry,
    far_query_slice,
    merge_disjoint_attention,
    merge_with_sink,
)
from halo.models.attention.inkling2_relative_flex import _one_document


def _causal_pairs(length: int, extent: int, *, distance_at_least: int) -> set[tuple[int, int]]:
    return {(query, key) for query in range(length) for key in range(query + 1) if query - key >= distance_at_least}


def _slice_pairs(length: int, extent: int) -> set[tuple[int, int]]:
    """Causal attention on the slices ``far_query_slice`` returns."""
    query_rows, key_rows = far_query_slice(length, extent)
    queries = range(query_rows.start, query_rows.stop)
    keys = range(key_rows.start, key_rows.stop)
    return {(query, keys[local_key]) for local, query in enumerate(queries) for local_key in range(local + 1)}


def test_the_far_slice_is_the_keys_at_or_past_the_relative_extent():
    """An off-by-one slice attends a near key or drops a far key."""
    length, extent = 32, 8
    assert _slice_pairs(length, extent) == _causal_pairs(length, extent, distance_at_least=extent)
    near = _causal_pairs(length, extent, distance_at_least=0) - _causal_pairs(length, extent, distance_at_least=extent)
    assert _slice_pairs(length, extent).isdisjoint(near)
    assert _slice_pairs(length, extent) | near == _causal_pairs(length, extent, distance_at_least=0)


def test_dense_far_flash_is_one_document_without_a_mask_or_a_window():
    yes = {
        "sliding_window": None,
        "attention_mask": None,
        "one_document": True,
        "head_dim": 128,
        "q_heads": 8,
        "kv_heads": 2,
        "dtype": torch.bfloat16,
        "cuda": True,
    }
    assert dense_far_geometry(**yes)
    assert not dense_far_geometry(**{**yes, "one_document": False})
    assert not dense_far_geometry(**{**yes, "sliding_window": 1024})
    assert not dense_far_geometry(**{**yes, "attention_mask": torch.ones(1, 4)})
    assert not dense_far_geometry(**{**yes, "cuda": False})
    assert not dense_far_geometry(**{**yes, "head_dim": 7})
    assert not dense_far_geometry(**{**yes, "dtype": torch.float32})
    assert not dense_far_geometry(**{**yes, "q_heads": 6, "kv_heads": 4})


def test_a_restart_inside_the_row_is_not_one_document():
    length = 12
    one = torch.arange(length).unsqueeze(0)
    packed = torch.cat([torch.arange(5), torch.arange(7)]).unsqueeze(0)
    assert _one_document(one, 1, length)
    assert not _one_document(packed, 1, length)
    assert _one_document(one, 1, length)


def _oracle(near, near_lse, far_band, far_lse, sinks):
    """Joint softmax of the two bands and a sink of value 0, written without the module's merge."""
    lse = torch.logaddexp(near_lse, far_lse)
    merged = near.float() * torch.exp(near_lse - lse).unsqueeze(-1) + far_band.float() * torch.exp(
        far_lse - lse
    ).unsqueeze(-1)
    sink = sinks.squeeze(-1).float()
    lse_tot = torch.logaddexp(lse, sink)
    out = (merged * torch.exp(lse - lse_tot).unsqueeze(-1)).to(near.dtype)
    return out.transpose(1, 2).contiguous(), lse_tot


def _bands(extent: int = 3):
    torch.manual_seed(4)
    batch, heads, length, dim = 2, 4, 9, 8
    near = torch.randn(batch, heads, length, dim)
    near_lse = torch.randn(batch, heads, length)
    far_band = torch.randn(batch, heads, length, dim)
    far_lse = torch.full((batch, heads, length), float("-inf"))
    far_band[:, :, :extent] = 0
    far_lse[:, :, extent:] = torch.randn(batch, heads, length - extent)
    sinks = torch.randn(batch, heads, length, 1)
    return near, near_lse, far_band, far_lse, sinks, extent


def test_the_merged_output_matches_the_joint_softmax_of_both_bands_and_the_sink():
    near, near_lse, far_band, far_lse, sinks, _extent = _bands()
    out, lse_tot = merge_with_sink(near, near_lse, far_band, far_lse, sinks)
    merged, _band_lse = merge_disjoint_attention(near, near_lse, far_band, far_lse)
    expect, expect_lse = _oracle(near, near_lse, far_band, far_lse, sinks)
    torch.testing.assert_close(out.float(), expect.float())
    torch.testing.assert_close(lse_tot, expect_lse)
    # The band merge alone is not the value the loss sees: the sink scale has to be in the output.
    assert not torch.allclose(out.float(), merged.float().transpose(1, 2))


def test_the_flash_backward_sees_the_merged_output_and_the_sink_inclusive_lse(monkeypatch):
    """A far-only log-sum-exp in that call makes the far-key gradient the wrong softmax."""
    near, near_lse, far_band, far_lse, sinks, extent = _bands()
    batch, heads, length, dim = near.shape
    query_rows, _key_rows = far_query_slice(length, extent)
    seen: dict[str, torch.Tensor] = {}

    def fake_forward(q, k, v, scale):
        assert q.shape[1] == length - extent
        assert k.shape[1] == length - extent
        out = far_band[:, :, extent:].transpose(1, 2).contiguous().expand_as(q).to(q.dtype)
        lse = far_lse[:, :, extent:].contiguous()
        return out, lse

    def fake_backward(grad, q, k, v, out, lse, scale):
        seen["grad"] = grad.detach()
        seen["out"] = out.detach()
        seen["lse"] = lse.detach()
        pattern = torch.arange(q.shape[1], device=q.device, dtype=q.dtype).view(1, -1, 1, 1)
        return pattern.expand_as(q).contiguous(), torch.ones_like(k), torch.full_like(v, 2)

    monkeypatch.setattr(far_flash, "_ops_cache", ("test", None, None))
    monkeypatch.setattr(far_flash, "_flash_forward", fake_forward)
    monkeypatch.setattr(far_flash, "_flash_backward", fake_backward)

    query = torch.randn(batch, heads, length, dim, requires_grad=True)
    key = torch.randn(batch, heads, length, dim, requires_grad=True)
    value = torch.randn(batch, heads, length, dim, requires_grad=True)
    near_in = near.detach().requires_grad_()
    lse_in = near_lse.detach().requires_grad_()
    sinks_in = sinks.detach().requires_grad_()
    out = far_flash.merge_far_flash(near_in, lse_in, query, key, value, sinks_in, 0.125, extent)
    assert out is not None
    out.float().square().sum().backward()

    expect, expect_lse = _oracle(near, near_lse, far_band, far_lse, sinks)
    torch.testing.assert_close(out.float(), expect.float())
    torch.testing.assert_close(seen["out"].float(), expect[:, query_rows].float())
    torch.testing.assert_close(seen["lse"], expect_lse[:, :, query_rows])
    grad_near, grad_lse, grad_sinks = _grad(near, near_lse, far_band, far_lse, sinks)
    torch.testing.assert_close(near_in.grad, grad_near)
    torch.testing.assert_close(lse_in.grad, grad_lse)
    torch.testing.assert_close(sinks_in.grad, grad_sinks)
    far_rows = query.grad[:, :, query_rows, 0]
    expected = torch.arange(length - extent, dtype=far_rows.dtype).view(1, 1, -1).expand_as(far_rows)
    assert torch.equal(far_rows, expected)
    assert torch.all(query.grad[:, :, :extent] == 0)


def test_only_a_hopper_fa3_signature_enables_the_far_call():
    """FA2 and a function with no signature stay off. The check reads the API once, in ``_find_ops``."""

    def fa2(q, k, v, dropout_p, softmax_scale, causal, window_size):
        return q

    def fa3(
        q,
        k,
        v,
        softmax_scale,
        causal,
        window_size_left,
        window_size_right,
        attention_chunk,
        pack_gqa,
        sm_margin,
    ):
        return q

    def fa3_backward(
        dout,
        q,
        k,
        v,
        out,
        softmax_lse,
        dq,
        dk,
        dv,
        softmax_scale,
        causal,
        window_size_left,
        window_size_right,
        deterministic,
    ):
        return dq, dk, dv

    assert not far_flash._accepts_fa3_call(fa2, far_flash._FA3_FORWARD)
    assert far_flash._accepts_fa3_call(fa3, far_flash._FA3_FORWARD)
    assert far_flash._accepts_fa3_call(fa3_backward, far_flash._FA3_BACKWARD)
    assert not far_flash._accepts_fa3_call(object(), far_flash._FA3_FORWARD)


def test_a_type_error_from_the_flash_call_propagates(monkeypatch):
    """The route does not catch a bad call and fall back to FlexAttention."""

    def boom(*_args, **_kwargs):
        raise TypeError("bad call")

    monkeypatch.setattr(far_flash, "_ops_cache", ("test", boom, boom))
    batch, heads, length, dim, extent = 1, 2, 4, 8, 2
    near = torch.zeros(batch, heads, length, dim)
    near_lse = torch.zeros(batch, heads, length)
    query = torch.zeros(batch, heads, length, dim)
    sinks = torch.zeros(batch, heads, length, 1)
    with pytest.raises(TypeError, match="bad call"):
        far_flash.merge_far_flash(near, near_lse, query, query, query, sinks, 1.0, extent)


def _grad(near, near_lse, far_band, far_lse, sinks):
    near = near.detach().requires_grad_()
    near_lse = near_lse.detach().requires_grad_()
    sinks = sinks.detach().requires_grad_()
    out, _lse = _oracle(near, near_lse, far_band, far_lse, sinks)
    out.float().square().sum().backward()
    return near.grad, near_lse.grad, sinks.grad


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
