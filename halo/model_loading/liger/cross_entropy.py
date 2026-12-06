"""Liger-backed cross-entropy scoped to ``transformers.loss.loss_utils``, the fused-loss forward every
toolkit causal-LM spec installs, the fused loss kept to its supervised rows, and the fused head loss a caller scoring
hidden states itself runs."""

from __future__ import annotations

import functools
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from liger_kernel.transformers import LigerCrossEntropyLoss
from liger_kernel.transformers.functional import CrossEntropyOutput, liger_fused_linear_cross_entropy
from liger_kernel.transformers.model import loss_utils as liger_loss_utils
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss, unpack_cross_entropy_result
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from transformers.loss import loss_utils

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, chunked_token_sum, cross_entropy_sum, logit_chunk_rows
from halo.models.head_transform import HeadTransform, resolve_head_transform, resolve_head_transform_spec
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names

# Captured before any patch so the CPU / unsupported-kwarg fallback below cannot recurse.
_TORCH_CROSS_ENTROPY = F.cross_entropy
# Captured before the patch that wraps it, so the wrapper cannot call itself.
_LIGER_FIXED_FLCE = liger_loss_utils.fixed_fused_linear_cross_entropy

# Share of ignored rows from which dropping them pays: below it the two row copies cost what the head GEMMs save.
_MIN_IGNORED_ROW_SHARE = 1 / 16

# Upper bound on one FLCE chunk's [rows, vocab] logits. Liger's default chunk_mem_const=1 splits a
# 262,144-row head into tens of tiny chunks and re-reads the head weight for each one. One budget,
# from the byte size, not from a sequence length.
_FLCE_TARGET_LOGITS_BYTES = 512 * 1024**2

# Image or audio inputs keep the class's stock forward. The fused head is the text loss.
_MULTIMODAL_INPUT_KEYS = ("pixel_values", "pixel_values_videos", "input_features", "mm_encoder_outputs")


@functools.lru_cache(maxsize=1)
def _default_ce():
    return LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="mean")


def liger_cross_entropy(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    size_average: bool | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    reduce: bool | None = None,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Drop-in ``F.cross_entropy`` backed by Liger; CPU tensors and deprecated ``size_average``/``reduce`` stay on
    torch, as Liger is Triton/CUDA-only."""
    if not input.is_cuda or size_average is not None or reduce is not None:
        return _TORCH_CROSS_ENTROPY(
            input,
            target,
            weight=weight,
            size_average=size_average,
            ignore_index=ignore_index,
            reduce=reduce,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )
    if weight is not None or (ignore_index, reduction, label_smoothing) != (LABEL_IGNORE_INDEX, "mean", 0.0):
        return LigerCrossEntropyLoss(
            weight=weight,
            ignore_index=ignore_index,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )(input, target)
    return _default_ce()(input, target)


class _AttributeOverride:
    """Read-through view of a module with attributes replaced; writes reach the wrapped module, so a later writer
    through ``torch.nn`` (upstream Liger's appliers) mutates the real one."""

    def __init__(self, wrapped, **overrides):
        object.__setattr__(self, "_wrapped", wrapped)
        object.__setattr__(self, "_overrides", overrides)

    def __getattr__(self, name: str):
        overrides = self.__dict__["_overrides"]
        return overrides[name] if name in overrides else getattr(self.__dict__["_wrapped"], name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self.__dict__["_wrapped"], name, value)


# ``loss_utils`` reaches cross-entropy only as ``nn.functional.cross_entropy``, so overriding its ``nn`` global
# redirects that call alone. Assigning ``torch.nn.functional.cross_entropy`` would swap the kernel process-wide,
# including CP's fp32 loss and any 3-D or soft-target call, which this replacement cannot serve.
_LOSS_UTILS_NN = _AttributeOverride(
    nn, functional=_AttributeOverride(nn.functional, cross_entropy=liger_cross_entropy)
)


def _cdiv(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


def resolve_flce_chunk_mem_const(num_tokens: int, vocab_size: int, hidden_size: int, element_size: int) -> int:
    """``chunk_mem_const`` that keeps one FLCE chunk's logits at or under :data:`_FLCE_TARGET_LOGITS_BYTES`.

    A short row is one chunk. A long row is split into power-of-two pieces of that budget. The weight
    gradient stays in Liger's default dtype."""
    if num_tokens <= 0 or vocab_size <= 0 or hidden_size <= 0 or element_size <= 0:
        return 1
    max_rows = max(1, _FLCE_TARGET_LOGITS_BYTES // (vocab_size * element_size))
    target_rows = 1 << (max_rows.bit_length() - 1)
    if num_tokens <= target_rows:
        return max(1, _cdiv(vocab_size, hidden_size))
    desired_chunks = _cdiv(num_tokens, target_rows)
    return max(1, vocab_size // (hidden_size * desired_chunks))


def _has_multimodal_inputs(kwargs: dict) -> bool:
    return any(kwargs.get(key) is not None for key in _MULTIMODAL_INPUT_KEYS)


def patch_loss_utils_cross_entropy() -> None:
    """Route ``transformers.loss.loss_utils``' cross-entropy through Liger. Idempotent."""
    loss_utils.nn = _LOSS_UTILS_NN


def fused_loss_on_supervised_rows(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    target: torch.Tensor,
    num_items_in_batch: torch.Tensor | int | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    *args,
    **kwargs,
) -> torch.Tensor | CrossEntropyOutput:
    """Liger's ``fixed_fused_linear_cross_entropy`` with the ignored rows dropped ahead of the kernel, which runs all
    three head GEMMs over a row whose label it then skips. The normalizer and the token accuracy count supervised rows
    only, so both are unchanged; a dropped row's hidden state gets the exact zero gradient the kernel writes, and its
    ``predicted_tokens`` entry the kernel's ``-1``. Rows stay whole below :data:`_MIN_IGNORED_ROW_SHARE`."""
    rows = (target != ignore_index).nonzero().squeeze(-1)
    kept, total = rows.numel(), target.numel()
    if kept == 0 or total - kept < total * _MIN_IGNORED_ROW_SHARE:
        return _LIGER_FIXED_FLCE(
            hidden_states, lm_head_weight, target, num_items_in_batch, ignore_index, *args, **kwargs
        )
    result = _LIGER_FIXED_FLCE(
        hidden_states.index_select(0, rows),
        lm_head_weight,
        target.index_select(0, rows),
        num_items_in_batch,
        ignore_index,
        *args,
        **kwargs,
    )
    if isinstance(result, CrossEntropyOutput) and result.predicted_tokens is not None:
        predicted = torch.full_like(target, -1, dtype=result.predicted_tokens.dtype)
        result.predicted_tokens = predicted.index_copy_(0, rows, result.predicted_tokens)
    return result


def patch_fused_loss_supervised_rows() -> None:
    """Route Liger's fused causal-LM loss through :func:`fused_loss_on_supervised_rows`: ``LigerForCausalLMLoss``
    reads the function off its module at each call, so every fused forward, Liger's and Halo's, takes it. Idempotent."""
    liger_loss_utils.fixed_fused_linear_cross_entropy = fused_loss_on_supervised_rows


def _resolve_fused_scoring(model: nn.Module, skip_logits: bool | None, has_labels: bool) -> tuple[bool, HeadTransform]:
    """Whether a forward scores through the fused loss (unset, a training forward with labels does), and the family's
    head transform; checked before the backbone runs."""
    if skip_logits and not has_labels:
        raise ValueError("skip_logits is True, but labels and shift_labels are None")
    if skip_logits is None:
        skip_logits = model.training and has_labels
    return skip_logits, resolve_head_transform_spec(type(model)).transform(model.config)


def _resolve_router_logits_flag(model: nn.Module, explicit: bool | None, router_aux_loss_in_head: bool) -> bool | None:
    """The ``output_router_logits`` to forward as the family's head does: an explicit value as given, True where only
    the config asks, else ``None`` (the backbone resolves an omitted flag from the config)."""
    requested = explicit if explicit is not None else get_config_field(model.config, "output_router_logits", False)
    if requested and router_aux_loss_in_head:
        raise ValueError(
            f"Liger fused_linear_cross_entropy on {type(model).__name__} requires "
            f"output_router_logits=False: the fused loss replaces the lm_head projection the "
            f"family's own head runs before assembling a router aux loss, so nothing would add "
            f"that term to the objective. Use moe_balancing: bias_update (or none), or set "
            f"fused_linear_cross_entropy: false in liger_kernel_config."
        )
    if explicit is not None:
        return explicit
    return True if requested else None


def _fused_causal_lm_loss(
    model: nn.Module, transform: HeadTransform, hidden_states: torch.Tensor, labels, shift_labels, kwargs: dict
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The fused loss and token accuracy over the kept hidden states. A logit scale folds onto them, the head keeps
    its first ``vocab_size`` rows, and a softcap runs in fp32 inside Liger's kernel."""
    if getattr(model.lm_head, "bias", None) is not None:
        raise ValueError(
            f"Liger fused_linear_cross_entropy computes logits from lm_head.weight alone, but "
            f"{type(model).__name__} carries an lm_head bias — the fused loss would silently "
            f"differ from the unfused one. Set fused_linear_cross_entropy: false for this "
            f"checkpoint."
        )
    # LigerForCausalLMLoss applies the shift, the `num_items_in_batch` normalisation matching ForCausalLMLoss (a mean
    # would normalise per-rank, scaling the loss by world_size), and the token accuracy TRL reads under
    # use_liger_kernel.
    fused_hidden_states = transform.scale_hidden(hidden_states)
    if transform.logit_scale is not None:
        fused_hidden_states = fused_hidden_states * transform.logit_scale
    if not fused_hidden_states.is_contiguous():
        fused_hidden_states = fused_hidden_states.contiguous()
    loss_kwargs = dict(kwargs)
    num_items = loss_kwargs.get("num_items_in_batch")
    if torch.is_tensor(num_items) and num_items.device != fused_hidden_states.device:
        loss_kwargs["num_items_in_batch"] = num_items.to(fused_hidden_states.device)
    weight, _ = transform.kept_rows(model.lm_head.weight, None)
    vocab_size, hidden_size = weight.shape
    num_tokens = fused_hidden_states.numel() // hidden_size
    if "chunk_mem_const" not in loss_kwargs:
        loss_kwargs["chunk_mem_const"] = resolve_flce_chunk_mem_const(
            num_tokens, vocab_size, hidden_size, fused_hidden_states.element_size()
        )
    result = LigerForCausalLMLoss(
        hidden_states=fused_hidden_states,
        lm_head_weight=weight,
        labels=labels,
        shift_labels=shift_labels,
        # Off the head, as a composite wrapper's `config.hidden_size` is the wrapper's.
        hidden_size=hidden_size,
        final_logit_softcapping=transform.softcap,
        **loss_kwargs,
    )
    loss, _, token_accuracy, _ = unpack_cross_entropy_result(result)
    return loss, token_accuracy


def build_lce_forward(
    router_aux_loss_in_head: bool = False,
    fp32_logits: bool = False,
    multimodal_fallback: Callable | None = None,
    *,
    min_fp32_logits_bytes: int = 0,
) -> Callable:
    """A fused-loss ``forward`` applying the family's head transform. A logit scale folds onto the hidden states
    (``(s·h) @ Wᵀ == s·(h @ Wᵀ)``), bit-exact in bf16 for power-of-two scales. A vocabulary cut keeps the head's first
    rows, and a softcap runs inside Liger's kernel. ``router_aux_loss_in_head`` refuses ``output_router_logits``, since
    nothing would add that term to the objective. ``fp32_logits`` casts the logits of a forward that returns them
    before the logit scale and softcap, as the family's own head does. Image or audio inputs call
    ``multimodal_fallback`` when one was saved. ``min_fp32_logits_bytes`` keeps the stock head until the fp32 logits
    plane reaches that size: below it, a cuBLAS GEMM is faster than the fused kernel. The backbone takes and returns
    the cache under the name its forward declares, since remote code keeps the legacy one."""

    @takes_legacy_cache_names
    def lce_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        skip_logits: bool | None = None,
        **kwargs,
    ) -> LigerMoeCausalLMOutputWithPast:
        if multimodal_fallback is not None and _has_multimodal_inputs(kwargs):
            fallback_cache_name = resolve_cache_name(multimodal_fallback)
            return multimodal_fallback(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                **{fallback_cache_name: cache},
                **kwargs,
            )
        shift_labels = kwargs.pop("shift_labels", None)
        # From kwargs: `honors_router_logits_flag` looks for this parameter on the forward, and declaring it would
        # report that a family whose head lacks it honors the flag, moving its router balancing off `bias_update`.
        explicit_router_logits = kwargs.pop("output_router_logits", None)
        skip_logits, transform = _resolve_fused_scoring(
            self, skip_logits, labels is not None or shift_labels is not None
        )
        router_logits_flag = _resolve_router_logits_flag(self, explicit_router_logits, router_aux_loss_in_head)
        if router_logits_flag is not None:
            kwargs["output_router_logits"] = router_logits_flag

        cache_name = resolve_cache_name(self.model.forward)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **{cache_name: cache},
            **kwargs,
        )

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        kept_hidden_states = outputs.last_hidden_state[:, slice_indices, :]
        if skip_logits and min_fp32_logits_bytes:
            rows = (
                kept_hidden_states.shape[0]
                if kept_hidden_states.ndim == 2
                else kept_hidden_states.shape[0] * kept_hidden_states.shape[1]
            )
            if rows * self.lm_head.weight.shape[0] * 4 < min_fp32_logits_bytes:
                skip_logits = False
        logits = loss = token_accuracy = None
        if skip_logits:
            loss, token_accuracy = _fused_causal_lm_loss(
                self, transform, kept_hidden_states, labels, shift_labels, kwargs
            )
        else:
            logits = transform.project(self.lm_head, kept_hidden_states, fp32_logits=fp32_logits)
            if labels is not None or shift_labels is not None:
                loss = self.loss_function(
                    logits=logits, labels=labels, shift_labels=shift_labels, vocab_size=logits.shape[-1], **kwargs
                )

        # Liger's own output class: TRL reads token_accuracy off it whenever use_liger_kernel is on.
        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=token_accuracy,
            logits=logits,
            cache=getattr(outputs, cache_name),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=getattr(outputs, "router_logits", None),
        )

    return lce_forward


class FusedHeadLossUnavailable(ValueError):
    """Liger's fused linear cross-entropy cannot reproduce a model's head path; the message says why."""


def fused_head_ce_sum(
    head: nn.Linear,
    transform: HeadTransform,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    frozen_head: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The fp32 cross-entropy summed over the rows of ``hidden`` under ``transform.project(head, hidden)``, and each
    supervised row's argmax (``-1`` when ignored), through Liger's fused linear cross-entropy: a loop over row chunks,
    each a head GEMM and a Triton cross-entropy kernel that writes the gradients in the forward, so no ``[N, V]`` logits
    plane exists. A logit scale needs a bias-free head; the softcap runs in the cross-entropy kernel. ``frozen_head``
    leaves the head out of the graph, as Liger keys the weight gradient on the weight's ``requires_grad``."""
    weight, bias = transform.kept_rows(head.weight, head.bias)
    if frozen_head:
        weight, bias = weight.detach(), None if bias is None else bias.detach()
    fused_hidden = transform.scale_hidden(hidden)
    if transform.logit_scale is not None:
        fused_hidden = fused_hidden * transform.logit_scale
    result = liger_fused_linear_cross_entropy(
        fused_hidden,
        weight,
        targets,
        bias,
        ignore_index=LABEL_IGNORE_INDEX,
        reduction="sum",
        softcap=transform.softcap,
        accum_dtype=torch.float32,
        return_predicted_tokens=True,
    )
    return result.loss, result.predicted_tokens


def fused_head_loss(model: nn.Module) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """:func:`fused_head_ce_sum` bound to ``model``'s head. Raises :class:`FusedHeadLossUnavailable` on a PEFT tuner or
    a low-precision module on the output embedding, an unverifiable head path, or a logit scale over a biased head."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s output embedding is a {type(head).__name__}, not a plain nn.Linear"
        )
    if any(getattr(module, "base_layer", None) is head for module in base.modules()):
        raise FusedHeadLossUnavailable(
            f"a PEFT tuner wraps {type(base).__name__}'s output embedding, whose delta the kernel would drop"
        )
    try:
        transform = resolve_head_transform(base)
    except (TypeError, ValueError) as error:
        raise FusedHeadLossUnavailable(str(error)) from error
    if transform.logit_scale is not None and head.bias is not None:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s logit scale multiplies a biased head, so it cannot fold onto the hidden states"
        )
    return functools.partial(fused_head_ce_sum, head, transform)


def head_token_ce_sum(model: nn.Module, *, fused: bool) -> Callable[..., torch.Tensor]:
    """``(hidden [N, H], targets [N], *, frozen_head) -> fp32 CE sum`` under ``model``'s head path, for hidden states
    the forward's own loss does not score: Liger's fused linear cross-entropy where ``fused`` and the rows sit on a GPU,
    else chunked fp32 logits, the fallback CP and PP use. An empty plane skips Liger, whose chunking divides by its
    length."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    transform = resolve_head_transform(base)
    chunk_rows = logit_chunk_rows(head.out_features)
    fused_loss = fused_head_loss(base) if fused else None

    def chunk_ce(frozen_head: bool, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        project = head
        if frozen_head:
            weight, bias = head.weight.detach(), None if head.bias is None else head.bias.detach()
            project = functools.partial(F.linear, weight=weight, bias=bias)
        return cross_entropy_sum(transform.project(project, hidden), targets)

    def score(hidden: torch.Tensor, targets: torch.Tensor, *, frozen_head: bool = False) -> torch.Tensor:
        if fused_loss is not None and hidden.is_cuda and targets.numel() > 0:
            return fused_loss(hidden, targets, frozen_head=frozen_head)[0]
        return chunked_token_sum(functools.partial(chunk_ce, frozen_head), hidden, targets, chunk_rows)

    return score
