"""lab.accounting: formulas against real modules."""
import pytest
import torch
from lab.accounting import arithmetic_intensity, flops, memory_bytes, parameters, step_time
from lab.gpt import GPT, GPTConfig
from torch import nn

BASE = GPTConfig(528, 128, 4, 4, 128)


@pytest.mark.parametrize("cfg", [BASE, GPTConfig(528, 64, 2, 2, 64), GPTConfig(100, 48, 3, 3, 20, ff_mult=2)])
def test_parameters_equal_the_real_tensors(cfg):
    model = GPT(cfg)
    counts = parameters(cfg)
    assert counts["total"] == sum(p.numel() for p in model.parameters())
    assert counts["token"] == model.token.weight.numel()
    assert counts["attention"] == sum(p.numel() for b in model.blocks for p in b.attention.parameters())
    assert counts["feed_forward"] == sum(p.numel() for b in model.blocks for p in b.feed_forward.parameters())


def test_base_is_942848():
    assert parameters(BASE)["total"] == 942_848


def linear_flops(module, T):
    """What the rule charges for linear maps, counted from the real modules."""
    total = 0
    for m in module.modules():
        if isinstance(m, nn.Linear):
            total += 2 * T * m.in_features * m.out_features + (T * m.out_features if m.bias is not None else 0)
    return total


def test_flops_of_linear_parts_match_the_real_modules():
    cfg, T = GPTConfig(528, 64, 2, 2, 64), 30
    model = GPT(cfg)
    counts = flops(cfg, T)
    gelu = cfg.layers * T * cfg.ff_mult * cfg.d
    assert counts["head"] == linear_flops(model.head, T)
    assert counts["feed_forward"] == sum(linear_flops(b.feed_forward, T) for b in model.blocks) + gelu
    products = cfg.layers * (2 + 2) * cfg.heads * T * T * cfg.head_d
    scale_and_softmax = cfg.layers * 4 * cfg.heads * T * T
    assert counts["attention"] == sum(linear_flops(b.attention, T) for b in model.blocks) + products + scale_and_softmax


def test_flops_scale_as_they_should():
    a, b = flops(BASE, 64), flops(BASE, 128)
    assert flops(BASE, 64, B=8)["total"] == 8 * a["total"]
    assert b["head"] == 2 * a["head"] and b["feed_forward"] == 2 * a["feed_forward"]
    assert 2 < b["attention"] / a["attention"] < 4, "linear maps grow with T, the score matrices with T squared"
    assert a["total"] == sum(v for k, v in a.items() if k != "total")


def test_memory_counts_adamw_twice_over():
    adamw, sgd = memory_bytes(BASE, 8, 128), memory_bytes(BASE, 8, 128, optimiser="sgd")
    P = parameters(BASE)["total"]
    assert adamw["parameters"] == 4 * P and adamw["optimiser"] == 2 * 4 * P and sgd["optimiser"] == 0
    assert memory_bytes(BASE, 8, 128, dtype_bytes=2)["parameters"] == 2 * P
    assert memory_bytes(BASE, 16, 128)["activations"] == 2 * adamw["activations"]
    assert adamw["total"] == sum(v for k, v in adamw.items() if k != "total")


def test_memory_estimate_is_the_right_size_for_activations():
    """The saved tensors of a real backward graph, against the estimate: within a factor of two."""
    cfg, B, T = GPTConfig(528, 64, 2, 2, 64), 4, 64
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t.numel() * t.element_size()) or t, lambda t: t):
        GPT(cfg)(torch.zeros((B, T), dtype=torch.long)).sum().backward()
    estimate = memory_bytes(cfg, B, T)["activations"]
    assert 0.5 < sum(saved) / estimate < 2


def test_intensity_grows_with_T():
    assert arithmetic_intensity(BASE, 128) > arithmetic_intensity(BASE, 16) > 0


def test_step_time():
    assert step_time(BASE, 8, 128, 10.0) == pytest.approx(flops(BASE, 128, 8)["total"] / 1e10)
    assert step_time(BASE, 8, 128, 20.0) == pytest.approx(step_time(BASE, 8, 128, 10.0) / 2)
