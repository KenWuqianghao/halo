"""fla's chunked gated delta rule for training, whose forward inside an activation-checkpoint recompute keeps the WY keys
``w``, the chunk states ``h`` and the corrected values ``v_new`` for the backward that runs right after it. fla's
backward rebuilds all three from the same inputs (``recompute_w_u_fwd``, ``chunk_gated_delta_rule_fwd_h``), as this one
does after any other forward."""

import torch
from fla.backends import BaseBackend, register
from fla.modules.norm.l2norm import l2norm_bwd, l2norm_fwd
from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu, chunk_gated_delta_rule_fwd_h
from fla.ops.common.chunk_o import chunk_bwd_dqkwg, chunk_bwd_dv_local, chunk_fwd_o
from fla.ops.gated_delta_rule.backends.flash_qla import FlashQLABackend
from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_intra
from fla.ops.gated_delta_rule.wy_fast import prepare_wy_repr_bwd, recompute_w_u_fwd
from fla.ops.utils import chunk_local_cumsum
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.index import prepare_chunk_indices
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard

from halo.models.gradient_checkpointing import in_backward_pass

# fla's own chunk size for the gated delta rule, which its fused intra-chunk forward requires.
_CHUNK_SIZE = 64
# fla's keyword-only options this path does not implement: a call that sets one stays on fla's function.
_FLA_KEYWORD_OPTIONS = ("use_gate_in_kernel", "head_first", "transpose_state_layout")


class RecomputeGatedDeltaRuleFunction(torch.autograd.Function):
    """fla's ``ChunkGatedDeltaRuleFunction`` for the per-token gate with no initial or final state: the same kernels on
    the same arguments. A forward inside a backward keeps ``w``, ``h`` and ``v_new`` on ``ctx`` rather than among the
    saved tensors, which a non-reentrant checkpoint requires to match its first pass's."""

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(ctx, q, k, v, g, beta, scale, cu_seqlens, cu_seqlens_cpu, chunk_indices, use_qk_l2norm_in_kernel):
        q_rstd, k_rstd = None, None
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)
        if chunk_indices is None and cu_seqlens is not None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, _CHUNK_SIZE, cu_seqlens_cpu=cu_seqlens_cpu)
        g = chunk_local_cumsum(
            g, chunk_size=_CHUNK_SIZE, scale=RCP_LN2, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices
        )
        w, u, A = chunk_gated_delta_rule_fwd_intra(
            k=k, v=v, g=g, beta=beta, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, chunk_size=_CHUNK_SIZE
        )
        h, v_new, _ = chunk_gated_delta_rule_fwd_h(
            k=k,
            w=w,
            u=u,
            g=g,
            initial_state=None,
            output_final_state=False,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=_CHUNK_SIZE,
        )
        o = chunk_fwd_o(
            q=q,
            k=k,
            v=v_new,
            h=h,
            g=g,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=_CHUNK_SIZE,
        )
        ctx.save_for_backward(q, q_rstd, k, k_rstd, v, g, beta, A, cu_seqlens, chunk_indices)
        ctx.kept = (w, h, v_new) if in_backward_pass() else None
        ctx.scale = scale
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        return o.to(q.dtype)

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do):
        q, q_rstd, k, k_rstd, v, g, beta, A, cu_seqlens, chunk_indices = ctx.saved_tensors
        if ctx.kept is None:
            w, u = recompute_w_u_fwd(k=k, v=v, beta=beta, A=A, g=g, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices)
            h, v_new, _ = chunk_gated_delta_rule_fwd_h(
                k=k,
                w=w,
                u=u,
                g=g,
                initial_state=None,
                output_final_state=False,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                chunk_size=_CHUNK_SIZE,
            )
        else:
            (w, h, v_new), ctx.kept = ctx.kept, None
        dv = chunk_bwd_dv_local(
            q=q,
            k=k,
            g=g,
            do=do,
            scale=ctx.scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=_CHUNK_SIZE,
        )
        dh, _, dv = chunk_gated_delta_rule_bwd_dhu(
            q=q,
            k=k,
            w=w,
            g=g,
            h0=None,
            dht=None,
            do=do,
            dv=dv,
            scale=ctx.scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=_CHUNK_SIZE,
        )
        dq, dk, dw, dg = chunk_bwd_dqkwg(
            q=q,
            k=k,
            v=v_new,
            w=w,
            g=g,
            h=h,
            dv=dv,
            do=do,
            dh=dh,
            scale=ctx.scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=_CHUNK_SIZE,
        )
        dk2, dv, db, dg2 = prepare_wy_repr_bwd(
            k=k, v=v, beta=beta, g=g, A=A, dw=dw, du=dv, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices
        )
        dk.add_(dk2)
        dg.add_(dg2)
        dg = chunk_local_cumsum(
            dg, chunk_size=_CHUNK_SIZE, reverse=True, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices
        )
        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)
        return dq.to(q), dk.to(k), dv.to(v), dg.to(g), db.to(beta), None, None, None, None, None


class RecomputeGatedDeltaRuleBackend(BaseBackend):
    """Takes fla's ``chunk_gated_delta_rule`` training calls it implements; a call under ``no_grad`` stays fla's."""

    backend_type = "halo_recompute"
    priority = FlashQLABackend.priority + 1

    def chunk_gated_delta_rule_verifier(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float | None = None,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        cu_seqlens_cpu: torch.LongTensor | None = None,
        chunk_indices: torch.LongTensor | None = None,
        cp_context=None,
        **kwargs,
    ) -> tuple[bool, str | None]:
        if not torch.is_grad_enabled():
            return False, "no backward follows"
        if initial_state is not None or output_final_state:
            return False, "a recurrent state passes in or out"
        if use_beta_sigmoid_in_kernel or allow_neg_eigval or state_v_first or cp_context is not None:
            return False, "an fla option this path does not implement"
        if (
            any(name in kwargs for name in _FLA_KEYWORD_OPTIONS)
            or kwargs.get("chunk_size", _CHUNK_SIZE) != _CHUNK_SIZE
        ):
            return False, "an fla option this path does not implement"
        heads, value_heads = q.shape[2], v.shape[2]
        if k.shape[2] != heads or value_heads % heads or (cu_seqlens is not None and q.shape[0] != 1):
            return False, "a call fla refuses, which fla's checks report"
        return True, None

    def chunk_gated_delta_rule(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float | None = None,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        cu_seqlens_cpu: torch.LongTensor | None = None,
        chunk_indices: torch.LongTensor | None = None,
        cp_context=None,
        **kwargs,
    ) -> tuple[torch.Tensor, None]:
        scale = k.shape[-1] ** -0.5 if scale is None else scale
        o = RecomputeGatedDeltaRuleFunction.apply(
            q, k, v, g, beta, scale, cu_seqlens, cu_seqlens_cpu, chunk_indices, use_qk_l2norm_in_kernel
        )
        return o, None


def register_recompute_gated_delta_rule() -> None:
    """Idempotent: fla's ``gated_delta_rule`` registry keys a backend by its type."""
    register("gated_delta_rule")(RecomputeGatedDeltaRuleBackend)
