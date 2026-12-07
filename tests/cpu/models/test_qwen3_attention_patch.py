"""Dense Qwen3's patched attention off the kernel: without Liger it is upstream's forward, with Liger serving the
norms and the rotary it keeps their sequence for tensors the kernel does not take, with a cache or without, and it
reads Liger's norm in each form a run binds it. The warm-up keys the kernel on the head counts each rank feeds it, a
TP shard's share included."""

import functools
import types
from datetime import timedelta
from unittest import mock

import pytest
import torch
from liger_kernel.transformers.rms_norm import LigerRMSNorm
from transformers import AutoModelForCausalLM, DistributedConfig, Qwen3Config, Qwen3MoeConfig
from transformers.models.qwen3 import modeling_qwen3

from halo.distributed.mesh import build_dp_tp_mesh, tp_submesh
from halo.distributed.tensor_parallel.hf_plan import finish_hf_tp_load, toolkit_tp_plan
from halo.model_loading import model_preparation
from halo.model_loading.parallel import tp as tp_loading
from halo.models.families import qwen3
from halo.models.families.qwen3 import UPSTREAM_ATTENTION_FORWARD
from tests.common.gloo import run_gloo_ranks
from tests.common.tiny_models import TINY_DENSE_FAMILY, build_tiny_family_checkpoint


def _tiny_model() -> modeling_qwen3.Qwen3ForCausalLM:
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    model_preparation.apply_family_patches(config, None)
    torch.manual_seed(0)
    return modeling_qwen3.Qwen3ForCausalLM(config)


def _loss_and_gradients(model, **inputs):
    model.zero_grad()
    loss = model(**inputs, labels=inputs["input_ids"]).loss
    loss.backward()
    return loss.detach(), [p.grad.clone() for p in model.parameters()]


@pytest.fixture
def inputs():
    torch.manual_seed(1)
    mask = torch.ones(2, 12, dtype=torch.long)
    mask[1, 9:] = 0
    return {"input_ids": torch.randint(0, 64, (2, 12)), "attention_mask": mask, "use_cache": False}


def _stock(model, **inputs):
    with mock.patch.object(modeling_qwen3.Qwen3Attention, "forward", UPSTREAM_ATTENTION_FORWARD):
        return _loss_and_gradients(model, **inputs)


@pytest.mark.parametrize("liger_serves", [False, True])
def test_off_the_kernel_the_patched_forward_returns_upstreams_bits(inputs, liger_serves):
    """CPU tensors never reach the kernel: with Liger reported on, the patch runs its own copy of upstream's body."""
    model = _tiny_model()
    assert modeling_qwen3.Qwen3Attention.forward is qwen3._attention_forward
    stock_loss, stock_grads = _stock(model, **inputs)
    with (
        mock.patch.object(qwen3, "_liger_serves_norms_and_rotary", return_value=liger_serves) as served,
        mock.patch.object(qwen3, "rms_norm_rotary") as kernel,
    ):
        loss, grads = _loss_and_gradients(model, **inputs)
    assert served.call_count == model.config.num_hidden_layers and kernel.call_count == 0
    assert torch.equal(loss, stock_loss)
    assert all(torch.equal(ours, theirs) for ours, theirs in zip(grads, stock_grads, strict=True))


def test_a_cached_forward_keeps_upstreams_logits_and_cache(inputs):
    model = _tiny_model().eval()
    with mock.patch.object(qwen3, "_liger_serves_norms_and_rotary", return_value=True), torch.no_grad():
        ours = model(**{**inputs, "use_cache": True})
    with mock.patch.object(modeling_qwen3.Qwen3Attention, "forward", UPSTREAM_ATTENTION_FORWARD), torch.no_grad():
        stock = model(**{**inputs, "use_cache": True})
    assert torch.equal(ours.logits, stock.logits)
    for ours_layer, stock_layer in zip(ours.cache.layers, stock.cache.layers, strict=True):
        assert torch.equal(ours_layer.keys, stock_layer.keys) and torch.equal(ours_layer.values, stock_layer.values)


def test_ligers_norm_is_read_in_every_form_a_run_binds_it():
    def configured(norm, casting_mode="llama", offset=0.0):
        norm.casting_mode, norm.offset, norm.in_place, norm.row_mode = casting_mode, offset, True, None
        return norm

    upstream = modeling_qwen3.Qwen3RMSNorm(8)
    assert not qwen3._is_liger_llama_norm(upstream)
    assert qwen3._is_liger_llama_norm(LigerRMSNorm(8))
    method = configured(modeling_qwen3.Qwen3RMSNorm(8))
    method.forward = types.MethodType(LigerRMSNorm.forward, method)
    partial = configured(modeling_qwen3.Qwen3RMSNorm(8))
    partial.forward = functools.partial(LigerRMSNorm.forward, partial)
    assert qwen3._is_liger_llama_norm(method) and qwen3._is_liger_llama_norm(partial)
    assert not qwen3._is_liger_llama_norm(LigerRMSNorm(8, casting_mode="gemma"))
    assert not qwen3._is_liger_llama_norm(LigerRMSNorm(8, offset=1.0))
    assert not qwen3._is_liger_llama_norm(LigerRMSNorm(8, row_mode=True))


def test_only_the_dense_qwen3_type_selects_the_patch():
    with mock.patch.object(model_preparation, "apply_qwen3_patches") as apply:
        model_preparation.apply_family_patches(Qwen3MoeConfig(), None)
        assert apply.call_count == 0
        model_preparation.apply_family_patches(Qwen3Config(), None)
        assert apply.call_count == 1


def _kernel_layouts_run(model, input_ids) -> set[tuple[int, int, int]]:
    """``(head width, query heads, key heads)`` of every call the forward makes to the kernel, which is stubbed."""
    seen = set()

    def kernel(q, _q_weight, _q_eps, k, *_args):
        seen.add((q.shape[-1], q.shape[-2], k.shape[-2]))
        return q, k

    with (
        mock.patch.object(qwen3, "_liger_serves_norms_and_rotary", return_value=True),
        mock.patch.object(qwen3, "_runs_kernel", return_value=True),
        mock.patch.object(qwen3, "rms_norm_rotary", side_effect=kernel),
    ):
        model(input_ids=input_ids, use_cache=False)
    return seen


def _warmed_layouts(model) -> set[tuple[int, int, int]]:
    """What ``warm_qwen3_kernels`` compiles, its parameter read as a CUDA one."""
    cuda = types.SimpleNamespace(device=torch.device("cuda"))
    with (
        mock.patch.object(model, "parameters", lambda: iter([cuda])),
        mock.patch.object(qwen3, "warm_rms_norm_rotary_kernels") as warm,
    ):
        qwen3.warm_qwen3_kernels(model)
    return {call.args[1:] for call in warm.call_args_list}


def _tp_warm_keys_worker(rank, checkpoint):
    """COLLECTIVE. At tp_size 2 each rank projects half the heads, and the warm-up keys the kernel on that half."""
    model_preparation.apply_family_patches(Qwen3Config.from_pretrained(checkpoint), None)
    mesh = build_dp_tp_mesh(2, 1, device_type="cpu")
    with (
        toolkit_tp_plan(AutoModelForCausalLM, Qwen3Config.from_pretrained(checkpoint)),
        tp_loading._toolkit_tp_mesh(mesh, tp_submesh(mesh)),
    ):
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint, distributed_config=DistributedConfig(tp_plan="auto", tp_size=2), dtype=torch.float32
        )
    finish_hf_tp_load(model, mesh, 2)
    config = model.config
    expected = {(config.head_dim, config.num_attention_heads // 2, config.num_key_value_heads // 2)}
    input_ids = torch.randint(0, config.vocab_size, (1, 16), generator=torch.Generator().manual_seed(0))
    assert _warmed_layouts(model) == _kernel_layouts_run(model, input_ids) == expected


def test_the_warm_up_keys_the_kernel_on_the_heads_each_rank_runs(tmp_path):
    model = _tiny_model()
    input_ids = torch.randint(0, 64, (1, 12))
    config = model.config
    expected = {(config.head_dim, config.num_attention_heads, config.num_key_value_heads)}
    assert _warmed_layouts(model) == _kernel_layouts_run(model, input_ids) == expected
    build_tiny_family_checkpoint(TINY_DENSE_FAMILY, str(tmp_path))
    run_gloo_ranks(_tp_warm_keys_worker, 2, str(tmp_path), pg_timeout=timedelta(seconds=60))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
