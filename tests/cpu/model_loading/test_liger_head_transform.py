#!/usr/bin/env python
"""Liger's fused loss trains the head transform each family declares on its ``HeadTransformSpec``. The kernel is
Triton-only, so torch computes the same contraction here."""

import types

import pytest
import torch
import triton
from transformers import Cohere2Config, Cohere2ForCausalLM, NemotronHConfig, NemotronHForCausalLM
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.models.cohere2_moe import Cohere2MoeConfig, Cohere2MoeForCausalLM
from transformers.models.glm4_moe_lite import Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM

from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.cross_entropy import resolve_flce_chunk_mem_const
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.head_transform import HeadTransform
from tests.common.models import (
    TINY_ALTERNATING_SLIDING_CONFIG,
    TINY_COHERE2_MOE_CONFIG,
    TINY_GLM4_MOE_LITE_CONFIG,
    TINY_NEMOTRON_H_CONFIG,
)
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model

# Four times the class default (0.0625), so a stale default would train a different loss.
LOGIT_SCALE = 0.25
# The tiny heads' logits reach about 1, so this cap bends the largest and leaves the rest near linear.
SOFTCAP = 0.5
# Inkling-2-Mini's head: its unpadded vocabulary and its hidden size.
MINI_VOCAB, MINI_HIDDEN = 200058, 2304
FAMILIES = {
    "cohere2": (Cohere2Config, Cohere2ForCausalLM, TINY_ALTERNATING_SLIDING_CONFIG),
    "cohere2_moe": (Cohere2MoeConfig, Cohere2MoeForCausalLM, TINY_COHERE2_MOE_CONFIG),
    "glm4_moe_lite": (Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM, TINY_GLM4_MOE_LITE_CONFIG),
    "nemotron_h": (NemotronHConfig, NemotronHForCausalLM, TINY_NEMOTRON_H_CONFIG),
}


def _torch_fused_loss(
    hidden_states,
    lm_head_weight,
    labels,
    hidden_size,
    shift_labels=None,
    final_logit_softcapping=None,
    chunk_mem_const=None,
    **kwargs,
):
    """``LigerForCausalLMLoss``'s contraction on any device, its softcap in fp32 as its kernel applies it."""
    logits = (hidden_states.reshape(-1, hidden_size) @ lm_head_weight.T).float()
    if final_logit_softcapping is not None:
        logits = torch.tanh(logits / final_logit_softcapping) * final_logit_softcapping
    logits = logits.view(*hidden_states.shape[:-1], -1)
    return ForCausalLMLoss(logits, labels, vocab_size=logits.shape[-1], shift_labels=shift_labels, **kwargs)


def _liger_chunk_rows(rows: int, chunk_mem_const: int) -> int:
    """The rows per chunk Liger 0.8's ``fused_linear_cross_entropy_forward`` cuts for Inkling-2-Mini's head."""
    increase = triton.cdiv(MINI_VOCAB, chunk_mem_const * MINI_HIDDEN)
    return min(triton.next_power_of_2(triton.cdiv(rows, increase)), rows)


def _tiny_fused_model(family: str, monkeypatch, **overrides):
    config_cls, model_cls, tiny = FAMILIES[family]
    torch.manual_seed(0)
    model = model_cls(config_cls(**{**tiny, **overrides})).train()
    spec = next(spec for spec in LIGER_FAMILY_SPECS if family in spec.model_types)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _torch_fused_loss)
    return model


def _batch(vocab_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(0, vocab_size, (2, 12), generator=generator)
    labels = input_ids.clone()
    labels[:, :3] = -100
    return input_ids, labels


@pytest.mark.parametrize("family", ["cohere2", "cohere2_moe"])
def test_fused_loss_trains_the_configured_logit_scale(family, monkeypatch):
    model = _tiny_fused_model(family, monkeypatch, logit_scale=LOGIT_SCALE)
    config_cls = FAMILIES[family][0]
    assert model.config.logit_scale == model.logit_scale == LOGIT_SCALE != config_cls().logit_scale
    input_ids, labels = _batch(model.config.vocab_size)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, labels=labels)
        fused = model(input_ids=input_ids, labels=labels)
        unfused = model(input_ids=input_ids, labels=labels, skip_logits=False)
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, native.loss)
    torch.testing.assert_close(unfused.logits, native.logits)
    torch.testing.assert_close(unfused.loss, native.loss)


def test_fused_loss_forwards_a_softcap(monkeypatch):
    """The kernel receives the family's softcap. The torch stand-in applies the same ``tanh`` form."""
    seen = {}
    model = _tiny_fused_model("glm4_moe_lite", monkeypatch, final_logit_softcapping=30.0)

    def _spy(*args, **kwargs):
        seen["softcap"] = kwargs.get("final_logit_softcapping")
        return _torch_fused_loss(*args, **kwargs)

    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _spy)
    input_ids, labels = _batch(model.config.vocab_size)
    with torch.no_grad():
        fused = model(input_ids=input_ids, labels=labels)
    assert seen["softcap"] == 30.0
    assert fused.logits is None
    assert torch.isfinite(fused.loss)


def test_flce_chunks_a_262k_head_under_the_byte_budget():
    """Gemma 4 at 4,096 tokens is one multi-chunk plan. A tiny head stays one chunk. No sequence-length switch."""
    wide = resolve_flce_chunk_mem_const(4096, 262144, 2816, 2)
    tiny = resolve_flce_chunk_mem_const(16, 128, 32, 2)
    assert wide > 1
    assert tiny >= 1


def test_fused_loss_applies_a_softcap_and_a_vocabulary_cut(monkeypatch):
    """The kernel scores the head's first ``vocab_size`` rows through the softcap; the cut rows take no gradient."""
    model = _tiny_fused_model("glm4_moe_lite", monkeypatch)
    kept = model.config.vocab_size // 2
    capped = types.SimpleNamespace(transform=lambda config: HeadTransform(softcap=SOFTCAP, vocab_size=kept))
    monkeypatch.setattr(cross_entropy, "resolve_head_transform_spec", lambda model_class: capped)
    input_ids, labels = _batch(model.config.vocab_size)
    labels = labels.remainder(kept).masked_fill(labels == -100, -100)
    with torch.no_grad():
        kept_head = model.model(input_ids=input_ids).last_hidden_state @ model.lm_head.weight[:kept].T
    expected = ForCausalLMLoss(torch.tanh(kept_head / SOFTCAP) * SOFTCAP, labels, vocab_size=kept)
    assert not torch.allclose(ForCausalLMLoss(kept_head, labels, vocab_size=kept), expected), "the cap is inert"

    fused = model(input_ids=input_ids, labels=labels)
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, expected)
    fused.loss.backward()
    assert model.lm_head.weight.grad[kept:].count_nonzero() == 0
    assert model.lm_head.weight.grad[:kept].count_nonzero() > 0


@pytest.mark.parametrize(
    "family",
    [
        TINY_MOE_FAMILIES["inkling2_text"],
        TINY_MOE_VLM_FAMILIES["inkling2"],
        TINY_MOE_FAMILIES["inkling2_loop_text"],
        TINY_MOE_VLM_FAMILIES["inkling2_loop"],
    ],
    ids=["inkling2_text", "inkling2", "inkling2_loop_text", "inkling2_loop"],
)
def test_inkling2s_fused_loss_is_its_softcapped_heads_loss(family, monkeypatch):
    """Every head class the Inkling 2 specs fuse by default, the composites the reference rows train included: the
    loss and every gradient."""
    torch.manual_seed(0)
    model = tiny_family_model(family, overrides={"final_logit_softcapping": SOFTCAP}).train()
    spec = next(spec for spec in LIGER_FAMILY_SPECS if model.config.model_type in spec.model_types)
    assert spec.flce_default and type(model).__name__ in spec.causal_lm
    input_ids, labels = _batch(model.lm_head.out_features)
    native = type(model).forward(model, input_ids=input_ids, labels=labels, use_cache=False)
    native.loss.backward()
    native_grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

    model.zero_grad(set_to_none=True)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _torch_fused_loss)
    fused = model(input_ids=input_ids, labels=labels, use_cache=False)
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, native.loss)
    fused.loss.backward()
    fused_grads = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
    assert fused_grads.keys() == native_grads.keys()
    for name, grad in fused_grads.items():
        torch.testing.assert_close(grad, native_grads[name], msg=name)


def test_inkling2s_unfused_head_upcasts_before_the_softcap():
    """Its head softcaps the fp32 projection; capping the bf16 one first rounds every value the cap bends."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_VLM_FAMILIES["inkling2_loop"], overrides={"final_logit_softcapping": SOFTCAP})
    model = model.to(torch.bfloat16).eval()
    spec = next(spec for spec in LIGER_FAMILY_SPECS if "inkling2_loop" in spec.model_types)
    input_ids, _ = _batch(model.lm_head.out_features)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, use_cache=False)
        apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
        unfused = model(input_ids=input_ids, use_cache=False)
        hidden = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        capped_in_bf16 = HeadTransform(softcap=SOFTCAP).project(model.lm_head, hidden).float()
    assert native.logits.dtype == unfused.logits.dtype == torch.float32
    assert torch.equal(unfused.logits, native.logits)
    assert not torch.equal(capped_in_bf16, native.logits), "the cast order is not what keeps them equal"


def test_fused_loss_chunks_a_thousand_rows_at_a_time(monkeypatch):
    """Liger's default cuts Inkling-2-Mini's head into about 64 chunks at any length, each rereading the 0.9 GB
    weight; the 512 MiB logits budget gives chunks of 1,024 bf16 rows, or one chunk for a shorter batch."""
    requested = []

    def record(hidden_states, lm_head_weight, labels, hidden_size, chunk_mem_const, **kwargs):
        requested.append(chunk_mem_const)
        return hidden_states.sum()

    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", record)
    model = types.SimpleNamespace(lm_head=torch.nn.Linear(MINI_HIDDEN, MINI_VOCAB, bias=False, device="meta"))
    expected = {512: 512, 1024: 1024, 4096: 1024, 16384: 1024, 32768: 1024, 131072: 2048}
    for rows in expected:
        hidden = torch.empty(1, rows, MINI_HIDDEN, device="meta", dtype=torch.bfloat16)
        cross_entropy._fused_causal_lm_loss(model, HeadTransform(), hidden, None, None, {})
    assert {rows: _liger_chunk_rows(rows, c) for rows, c in zip(expected, requested, strict=True)} == expected
    assert _liger_chunk_rows(16384, 1) == 256, "Liger's default chunking changed; re-derive the chunk size"


@pytest.mark.parametrize("packed", [False, True], ids=["plain", "packed"])
def test_nemotrons_fused_loss_is_its_heads_loss(monkeypatch, packed):
    """Its forward hands every kwarg to the loss too, and the packed row's marker must stop at the backbone."""
    apply_nemotron_h_patches()
    model = _tiny_fused_model("nemotron_h", monkeypatch)
    input_ids, labels = _batch(model.config.vocab_size)
    kwargs = {"use_cache": False}
    if packed:
        kwargs["seq_idx"] = torch.tensor([[0] * 5 + [1] * 7] * 2, dtype=torch.int32)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, labels=labels, **kwargs)
        fused = model(input_ids=input_ids, labels=labels, **kwargs)
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, native.loss)


def test_nemotrons_unfused_logits_stay_in_the_dtype_its_head_returns(monkeypatch):
    """Its head casts them to fp32, where a log-softmax runs on TRL's fp32 branch; the bf16 branch rounds log-probs."""
    model = _tiny_fused_model("nemotron_h", monkeypatch).to(torch.bfloat16).eval()
    input_ids, _ = _batch(model.config.vocab_size)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids)
        unfused = model(input_ids=input_ids)
        model.forward = types.MethodType(cross_entropy.build_lce_forward(), model)
        uncast = model(input_ids=input_ids)
    assert native.logits.dtype == unfused.logits.dtype == torch.float32
    assert torch.equal(unfused.logits, native.logits)
    assert uncast.logits.dtype == torch.bfloat16, "the cast is not what keeps them in fp32"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
