"""What the chapter claims, within tolerances: this is what CI checks. Each check also rejects a broken version.

The layer against a direct sum, and against weights without their column when the shapes happen to broadcast; the
balancing term's value and its floor; top-1 with renormalised weights against Switch Transformers' weight; the bias
balancer's update; causality and parameter counts. The cached runs are `reference`.
"""
import math
import statistics
import sys
from pathlib import Path

import pytest
import torch
from lab import checks
from lab.gpt import GPT, GPTConfig
from lab.modern import MoEFeedForward

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "exercises"))
from bias import BiasBalanced  # noqa: E402
from moe import CFG, MOE, MoEGPT, make  # noqa: E402
from probes import SwitchFeedForward  # noqa: E402

SMALL = GPTConfig(40, 8, 2, 2, 12)


def direct(moe, x):
    """Each token's top-k experts, one at a time, weighted by the renormalised probabilities."""
    probs = moe.router(x).softmax(-1)
    weight, chosen = probs.topk(moe.top_k, dim=-1)
    weight = weight / weight.sum(-1, keepdim=True)
    return torch.stack([sum(w * moe.experts[e](x[i]) for w, e in zip(weight[i], chosen[i], strict=True))
                        for i in range(len(x))])


class NoColumn(MoEFeedForward):
    """The staged slip: weight[token, slot] without its column."""

    def forward(self, x):
        probs = self.router(x).softmax(-1)
        weight, chosen = probs.topk(self.top_k, dim=-1)
        weight = weight / weight.sum(-1, keepdim=True)
        out = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            token, slot = (chosen == e).nonzero(as_tuple=True)
            out.index_add_(0, token, expert(x[token]) * weight[token, slot])
        return out


@pytest.mark.parametrize("make_layer", [MoEFeedForward, NoColumn])
def test_layer_is_the_weighted_sum_of_its_chosen_experts(make_layer):
    torch.manual_seed(0)
    layer = make_layer(GPTConfig(40, 8, 2, 1, 12), experts=2, top_k=2)
    x = torch.randn(8, 8)  # 8 tokens of width 8, each in both experts: the slip broadcasts silently
    with torch.no_grad():
        assert torch.allclose(layer(x), direct(layer, x), atol=1e-6) == (make_layer is MoEFeedForward)


def test_without_the_column_the_usual_shapes_crash():
    torch.manual_seed(0)
    with pytest.raises(RuntimeError, match="must match"):
        NoColumn(GPTConfig(40, 64, 4, 1, 12), experts=16, top_k=2)(torch.randn(1024, 64))


def test_load_and_balancing_term():
    torch.manual_seed(0)
    layer = MoEFeedForward(GPTConfig(40, 8, 2, 1, 12), experts=4, top_k=2, aux_coef=0.5)
    x = torch.randn(3, 5, 8)
    probs = layer.router(x.reshape(-1, 8)).softmax(-1)
    chosen = probs.topk(2, dim=-1).indices
    share = torch.bincount(chosen.flatten(), minlength=4) / chosen.numel()
    assert layer(x).shape == x.shape and torch.allclose(layer.load.sum(), torch.tensor(1.0))
    assert torch.allclose(layer.load, share)
    assert torch.allclose(layer.aux, 0.5 * 4 * (share * probs.mean(0)).sum())
    f = torch.full((4,), 0.25)
    assert torch.isclose(4 * (f * f).sum(), torch.tensor(1.0))  # the floor, at an even load


def test_top1_renormalised_gives_the_router_no_gradient():
    torch.manual_seed(0)
    x = torch.randn(32, 8)
    for make_layer, expected in ((MoEFeedForward, False), (SwitchFeedForward, True)):
        torch.manual_seed(1)
        layer = make_layer(GPTConfig(40, 8, 2, 1, 12), 4, 1, 0.0)
        layer(x).pow(2).sum().backward()
        grad = layer.router.weight.grad
        assert (grad is not None and grad.abs().max() > 1e-6) == expected


def test_bias_balancer_moves_only_while_training_and_does_not_weigh():
    torch.manual_seed(0)
    layer = BiasBalanced(GPTConfig(40, 8, 2, 1, 12), experts=4, top_k=2)
    x = torch.randn(64, 8)
    layer(x)
    assert torch.allclose(layer.bias.abs(), torch.full((4,), 0.001))
    assert torch.allclose(layer.bias.sign(), -torch.sign(layer.load - 0.25))
    before = layer.bias.clone()
    with torch.no_grad():
        layer(x)
    layer.eval()
    layer(x)
    assert torch.equal(layer.bias, before)
    with torch.no_grad():
        layer.bias.zero_()
        layer.bias[3] = 10.0  # every token now picks expert 3, but its weight is still a probability
        out = layer(x)
    assert (layer.load[3] - 0.5).abs() < 1e-6 and out.isfinite().all()


def test_noise_only_while_training():
    torch.manual_seed(0)
    model = MoEGPT(SMALL, noise=1.0, experts=4, top_k=2)
    ids = torch.randint(40, (2, 12))
    model.eval()
    assert torch.equal(model(ids), model(ids))
    model.train()
    assert not torch.equal(model(ids), model(ids))


@pytest.mark.parametrize("spec", [{"experts": 4, "top_k": 2}, {"experts": 4, "top_k": 1}])
def test_mixture_models_are_causal(spec):
    torch.manual_seed(0)
    checks.assert_causal(MoEGPT(SMALL, **spec).eval(), SMALL.vocab_size, length=12)


def test_parameter_counts():
    count = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    assert count(make({"ff_mult": 4})) == 171_264 and count(make({"ff_mult": 32})) == 633_600
    assert count(make(MOE)) == 637_568 and count(make({"experts": 16, "top_k": 1})) == 1_165_952
    assert count(GPT(CFG).blocks[0].feed_forward) == 33_088


@pytest.mark.reference
def test_the_cached_runs():
    from moe import run

    def mean(**spec):
        return statistics.mean(run(seed, **spec)["val"] for seed in (1, 2, 3))

    def effective(shares):
        return 2 ** -sum(s * math.log2(s) for s in shares if s > 0)

    assert mean(**MOE) < mean(ff_mult=4) - 0.2
    assert abs(mean(ff_mult=32) - mean(ff_mult=4)) < 0.02
    plain = run(1, **{**MOE, "aux_coef": 0.0})
    assert effective(plain["load"][plain["steps"].index(25)][1]) < 3
    assert run(1, **{**MOE, "aux_coef": 10.0})["val"] > run(1, **MOE)["val"] + 0.2
