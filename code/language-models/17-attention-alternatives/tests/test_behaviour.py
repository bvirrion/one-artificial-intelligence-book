"""What the chapter claims, within tolerances: this is what CI checks. Each check also rejects a broken version.

The convolution against a direct sum, and against padding on both sides; each mixer's loop against its one-token
step; causality of every model; the decays' parametrisation; the RWKV-style average against a naive one that
overflows; the streamer's reset. The cached runs are `reference`.
"""
import statistics
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from lab import checks
from lab.gpt import GPTConfig

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "exercises"))
from alt import CFG, MIXERS, AltGPT, Streamer  # noqa: E402
from mixers import RWKV, SSM, Selective, causal_conv  # noqa: E402

SMALL = GPTConfig(40, 16, 2, 2, 12)


def both_sides_conv(u, kernel):
    """The staged slip: half the zeros on each side."""
    T = u.shape[1]
    padded = F.pad(u.transpose(1, 2), ((T - 1) // 2, T // 2))
    return F.conv1d(padded, kernel[:, :T].flip(-1).unsqueeze(1), groups=u.shape[2]).transpose(1, 2)


def direct(u, kernel):
    T = u.shape[1]
    return torch.stack([sum(kernel[:, j] * u[:, t - j] for j in range(t + 1)) for t in range(T)], 1)


@pytest.mark.parametrize("conv", [causal_conv, both_sides_conv])
def test_convolution_is_the_causal_sum(conv):
    torch.manual_seed(0)
    u, kernel = torch.randn(2, 9, 3), torch.randn(3, 9)
    assert torch.allclose(conv(u, kernel), direct(u, kernel), atol=1e-5) == (conv is causal_conv)


@pytest.mark.parametrize("make", [SSM, Selective, RWKV])
def test_forward_equals_one_token_at_a_time(make):
    torch.manual_seed(0)
    layer, x = make(16), torch.randn(3, 11, 16)
    state, outs = layer.start(3), []
    for t in range(11):
        y, state = layer.step(x[:, t], state)
        outs.append(y)
    assert torch.allclose(layer(x), torch.stack(outs, 1), atol=1e-5)


@pytest.mark.parametrize("kind", list(MIXERS))
def test_every_model_is_causal(kind):
    torch.manual_seed(0)
    checks.assert_causal(AltGPT(SMALL, kind), SMALL.vocab_size, length=12)


def test_padding_on_both_sides_is_caught():
    class Leaky(SSM):
        def forward(self, x):
            u = self.inp(x)
            y = both_sides_conv(u, self.kernel(x.shape[1])) + self.skip * u
            return self.out(y * F.silu(self.gate(x)))

    torch.manual_seed(0)
    model = AltGPT(SMALL, "ssm")
    for block in model.blocks:
        block.attention.__class__ = Leaky
    with pytest.raises(AssertionError):
        checks.assert_causal(model, SMALL.vocab_size, length=12)


def test_recurrent_models_have_no_position_table():
    assert not hasattr(AltGPT(SMALL, "selective"), "position") and hasattr(AltGPT(SMALL, "hybrid"), "position")


def test_decays_stay_inside_the_unit_interval():
    layer = SSM(8)
    with torch.no_grad():
        for value in (-30.0, 0.0, 30.0):
            layer.log_rate.fill_(value)
            a = layer.decays()
            assert ((a >= 0) & (a <= 1)).all()
    unstable = torch.tensor(1.1) ** torch.arange(1024)
    assert not unstable.isfinite().all()


def naive_rwkv(layer, x):
    """The average with plain exponentials: right for small keys, overflows for large ones."""
    previous = F.pad(x, (0, 0, 1, -1))
    k, v, r = layer.project(x, previous)
    w, u = layer.log_w.exp(), layer.bonus
    outs = []
    for t in range(x.shape[1]):
        weights = [torch.exp(-(t - 1 - i) * w + k[:, i]) for i in range(t)]
        num = sum((wi * v[:, i] for i, wi in enumerate(weights)), torch.zeros_like(u)) + torch.exp(u + k[:, t]) * v[:, t]
        den = sum(weights, torch.zeros_like(u)) + torch.exp(u + k[:, t])
        outs.append(num / den)
    return layer.out(torch.sigmoid(r) * torch.stack(outs, 1))


@pytest.mark.parametrize("scale", [1.0, 200.0])
def test_rwkv_average_is_stable(scale):
    torch.manual_seed(0)
    layer = RWKV(8)
    with torch.no_grad():
        layer.key.weight.mul_(scale)
    x = torch.randn(2, 7, 8)
    ours, naive = layer(x), naive_rwkv(layer, x)
    assert ours.isfinite().all()
    assert torch.allclose(ours, naive, atol=1e-5) == (scale == 1.0)


def test_streamer_reset_restores_a_fresh_state():
    torch.manual_seed(0)
    model = AltGPT(SMALL, "selective").eval()
    stream = Streamer(model)

    def state_after(prompt):
        for i in prompt:
            stream.next_logits(i)
        return stream.states[0].clone()

    fresh = state_after((3, 4, 5))
    carried = state_after((3, 4, 5))  # no reset: the first prompt is still in the state
    stream.reset()
    again = state_after((3, 4, 5))
    assert torch.equal(fresh, again)
    assert (fresh - carried).abs().max() > 1e-3 * fresh.abs().max()


def test_parameter_counts():
    counts = {kind: sum(p.numel() for p in AltGPT(CFG, kind).parameters()) for kind in MIXERS}
    assert counts == {"attention": 171_264, "ssm": 162_176, "selective": 170_496, "rwkv": 167_808,
                      "hybrid": 172_928}


@pytest.mark.reference
def test_the_cached_runs():
    from alt import run

    mean = {kind: statistics.mean(run(seed, kind)["val"] for seed in (1, 2, 3)) for kind in MIXERS}
    assert mean["ssm"] < mean["attention"] - 0.1
    assert all(abs(run(1, kind)["val"] - run(2, kind)["val"]) < 0.05 for kind in MIXERS)
