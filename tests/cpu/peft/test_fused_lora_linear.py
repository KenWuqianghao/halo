#!/usr/bin/env python
"""The one-node LoRA linear against PEFT's own forward: the same output and gradients bit for bit, with dropout, a
bias and any scaling, alone and where adapted layers share an input; PEFT's forward for every state the node does not
express; the install on plain linear adapters only; and a trainer run that trains PEFT's adapters with it."""

import copy
import pickle

import pytest
import torch
from peft import LoraConfig, inject_adapter_in_model
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from torch.utils.checkpoint import checkpoint

from halo.models import lora_linear
from halo.models.lora_linear import apply_fused_lora_linear
from halo.trainers import distributed_trainer
from tests.common.tiny_models import word_level_tokenizer
from tests.cpu.peft.test_adapter_only_resume_dtype import WORDS, _peft_model, _trainable, _trainer

RANK, IN_FEATURES, OUT_FEATURES = 8, 24, 40
FUSED_NODE = "_LoraLinearFunctionBackward"


class _Block(nn.Module):
    def __init__(self, in_features: int = IN_FEATURES, out_features: int = OUT_FEATURES, bias: bool = False):
        super().__init__()
        self.proj = nn.Linear(in_features, out_features, bias=bias)
        self.embed = nn.Embedding(16, in_features)

    def forward(self, x):
        return self.proj(x)


class _SharedInput(nn.Module):
    """Three adapted projections of one hidden state, as an attention block's q, k and v read it."""

    def __init__(self, width: int = IN_FEATURES):
        super().__init__()
        self.first, self.q, self.k, self.v = (nn.Linear(width, width, bias=False) for _ in range(4))

    def forward(self, x):
        hidden = self.first(x)
        return torch.tanh(self.q(hidden)) * torch.tanh(self.k(hidden)) + self.v(hidden)


def _adapted(model: nn.Module, targets: list[str], *, rank: int = RANK, alpha: int = 16, dtype=torch.float32, **lora):
    """``(stock, fused)``: ``model`` with a LoRA adapter on ``targets`` and its copy holding the one-node forward.
    ``lora_B`` leaves its zero init, so the adapter term reaches the output."""
    torch.manual_seed(0)
    stock = inject_adapter_in_model(LoraConfig(r=rank, lora_alpha=alpha, target_modules=targets, **lora), model)
    stock.to(dtype)
    for name, param in stock.named_parameters():
        if "lora_B" in name:
            nn.init.normal_(param, std=0.5)
    fused = copy.deepcopy(stock)
    assert apply_fused_lora_linear(fused) == len(targets)
    return stock, fused


def _is_fused(output: torch.Tensor) -> bool:
    return type(output.grad_fn).__name__ == FUSED_NODE


def _output_and_gradients(model: nn.Module, x: torch.Tensor, dy: torch.Tensor, run) -> list[torch.Tensor | None]:
    """The output, the input's gradient and every adapter gradient. Seeded, so both models draw one dropout mask."""
    torch.manual_seed(1)
    out = run(model, x)
    out.backward(dy)
    return [out.detach(), x.grad, *(param.grad for name, param in model.named_parameters() if "lora_" in name)]


def assert_matches_peft(
    model: nn.Module, targets: list[str], *, rows=(3, 5), device="cpu", run=None, change=None, input_grad=True, **lora
):
    """``model`` under LoRA on ``targets`` gives PEFT's output and gradients bit for bit through the one-node forward,
    on ``device``, for a ``[*rows, width]`` input, after ``change`` on both copies."""
    stock, fused = _adapted(model, targets, **lora)
    for copy_ in (stock, fused):
        copy_.to(device)
        if change is not None:
            change(copy_)
    first = fused.get_submodule(targets[0])
    x = torch.randn(*rows, first.in_features, device=device, dtype=first.base_layer.weight.dtype)
    assert _is_fused(first(x))
    with torch.no_grad():
        dy = torch.randn_like(stock(x))
    run = run or (lambda model, x: model(x))

    expected = _output_and_gradients(stock, x.clone().requires_grad_(input_grad), dy, run)
    got = _output_and_gradients(fused, x.clone().requires_grad_(input_grad), dy, run)

    assert any(tensor is not None and tensor.abs().sum() > 0 for tensor in got[1:])
    for position, (want, have) in enumerate(zip(expected, got, strict=True)):
        same = have is None if want is None else have is not None and torch.equal(want, have)
        assert same, f"tensor {position} of (output, x.grad, *adapter grads) differs from PEFT's"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "scaling", [{"alpha": 16}, {"alpha": 12}, {"alpha": 16, "use_rslora": True}], ids=["2", "1.5", "rslora"]
)
@pytest.mark.parametrize("dropout", [0.0, 0.25])
@pytest.mark.parametrize("bias", [False, True])
def test_output_and_gradients_are_pefts_bit_for_bit(dtype, scaling, dropout, bias):
    assert_matches_peft(_Block(bias=bias), ["proj"], lora_dropout=dropout, dtype=dtype, **scaling)


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_gradients_match_under_a_checkpoint(use_reentrant):
    def run(model, x):
        return checkpoint(model, x, use_reentrant=use_reentrant)

    assert_matches_peft(_Block(), ["proj"], lora_dropout=0.25, run=run)


@pytest.mark.parametrize("dropout", [0.0, 0.25])
def test_an_input_shared_by_adapted_layers_accumulates_pefts_gradient(dropout):
    assert_matches_peft(_SharedInput(), ["first", "q", "k", "v"], lora_dropout=dropout, rows=(2, 7))


def _freeze_lora_a(block):
    block.proj.lora_A["default"].weight.requires_grad_(False)


@pytest.mark.parametrize(
    "case",
    [
        {"rows": (6,)},
        {"rows": (2, 3, 5)},
        {"input_grad": False},
        {"change": nn.Module.eval},
        {"change": _freeze_lora_a},
    ],
    ids=["two_dims", "four_dims", "input_without_grad", "eval_mode", "frozen_lora_a"],
)
def test_gradients_match_on_other_inputs_and_modes(case):
    assert_matches_peft(_Block(bias=True), ["proj"], lora_dropout=0.25, **case)


def test_a_weight_modified_in_place_before_the_backward_raises():
    _, fused = _adapted(_Block(), ["proj"])
    out = fused(torch.randn(2, 3, IN_FEATURES, requires_grad=True))
    with torch.no_grad():
        fused.proj.lora_B["default"].weight.mul_(2)

    with pytest.raises(RuntimeError, match="modified in place"):
        out.sum().backward()


def _merge(block):
    block.proj.merge()


def _disable(block):
    block.proj.enable_adapters(False)


def _train_the_base(block):
    block.proj.base_layer.weight.requires_grad_(True)


def _hook_the_base(block):
    block.proj.base_layer.register_forward_hook(lambda module, inputs, output: output)


def _hook_lora_a(block):
    block.proj.lora_A["default"].register_forward_hook(lambda module, inputs, output: output)


def _activate_a_second_adapter(block):
    block.proj.update_layer("other", RANK, lora_alpha=16, config=LoraConfig(r=RANK, lora_alpha=16))
    block.proj.set_adapter(["default", "other"])


def _keep_the_adapter_in_fp32(block):
    block.proj.base_layer.to(torch.bfloat16)


@pytest.mark.parametrize(
    "change",
    [
        _merge,
        _disable,
        _train_the_base,
        _hook_the_base,
        _hook_lora_a,
        _activate_a_second_adapter,
        _keep_the_adapter_in_fp32,
    ],
    ids=lambda f: f.__name__,
)
def test_a_state_the_node_does_not_express_takes_pefts_forward(change):
    stock, fused = _adapted(_Block(), ["proj"])
    change(stock)
    change(fused)
    x = torch.randn(2, 3, IN_FEATURES, dtype=stock.proj.base_layer.weight.dtype)

    out = fused(x)

    assert not _is_fused(out)
    assert torch.equal(out, stock(x))


@pytest.mark.parametrize("variant", [{"use_dora": True}, {"lora_bias": True}], ids=["dora", "lora_bias"])
def test_a_variant_adapter_takes_pefts_forward(variant):
    stock, fused = _adapted(_Block(), ["proj"], **variant)
    x = torch.randn(2, 3, IN_FEATURES)

    out = fused(x)

    assert not _is_fused(out) and torch.equal(out, stock(x))


def test_autocast_and_an_extra_argument_take_pefts_forward():
    stock, fused = _adapted(_Block(), ["proj"])
    x = torch.randn(2, 3, IN_FEATURES)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        out, expected = fused(x), stock(x)
    assert not _is_fused(out) and torch.equal(out, expected)

    names = ["default", "default"]
    out = fused.proj(x, adapter_names=names)
    assert not _is_fused(out) and torch.equal(out, stock.proj(x, adapter_names=names))


@pytest.mark.parametrize(
    "x",
    [torch.randn(IN_FEATURES, 6).t(), torch.randn(IN_FEATURES, 2, 3).permute(1, 2, 0), torch.randn(1, IN_FEATURES)],
    ids=["transposed", "permuted", "single_row"],
)
def test_a_strided_or_single_row_input_takes_pefts_forward(x):
    stock, fused = _adapted(_Block(), ["proj"])

    out = fused(x)

    assert not _is_fused(out) and torch.equal(out, stock(x))


def test_the_install_takes_plain_linear_adapters_once_and_survives_a_copy_and_a_pickle():
    torch.manual_seed(0)
    block = inject_adapter_in_model(LoraConfig(r=RANK, target_modules=["proj", "embed"]), _Block())

    assert apply_fused_lora_linear(block) == 1
    bound = block.proj.forward
    assert apply_fused_lora_linear(block) == 1 and block.proj.forward is bound
    assert "forward" not in vars(block.embed)

    x = torch.randn(2, IN_FEATURES)
    for clone in (copy.deepcopy(block), pickle.loads(pickle.dumps(block))):
        out = clone(x)
        assert _is_fused(out) and torch.equal(out, block(x))
        assert clone.proj.forward.args[0] is clone.proj


def test_a_trainer_run_holds_the_node_and_trains_pefts_adapters(tmp_path, monkeypatch):
    tokenizer = word_level_tokenizer(WORDS)
    node_calls = []
    node_apply = lora_linear._LoraLinearFunction.apply
    monkeypatch.setattr(
        lora_linear._LoraLinearFunction, "apply", lambda *operands: node_calls.append(1) or node_apply(*operands)
    )
    fused = _trainer(_peft_model(0, tokenizer), tokenizer, str(tmp_path / "fused"))
    adapted = [module for module in fused.model.modules() if type(module) is LoraLinear]
    assert adapted and all("forward" in vars(module) for module in adapted)
    fused.train()
    assert node_calls, "premise: the run's forwards took the node"

    monkeypatch.setattr(distributed_trainer, "apply_fused_lora_linear", lambda model: 0)
    stock = _trainer(_peft_model(0, tokenizer), tokenizer, str(tmp_path / "stock"))
    assert not any("forward" in vars(module) for module in stock.model.modules() if type(module) is LoraLinear)
    stock.train()

    trained = _trainable(fused.model)
    for name, want in _trainable(stock.model).items():
        assert torch.equal(want, trained[name]), name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
