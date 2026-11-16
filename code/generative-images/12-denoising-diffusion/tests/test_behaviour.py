"""The chapter's pieces on small inputs: the closed form against the chain, the posterior
against Bayes' rule, the network's interface, the targets and the bound's weights."""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from s01_forward import BETAS, T  # noqa: E402
from s02_closed_form import ALPHA_BAR, q_sample, q_sample_slip  # noqa: E402
from s03_snr import snr  # noqa: E402
from s04_posterior import posterior  # noqa: E402
from s05_network import Denoiser  # noqa: E402
from s06_train import loss, target  # noqa: E402
from s10_bound import RATIO, WEIGHT  # noqa: E402


def gen(seed):
    return torch.Generator().manual_seed(seed)


def test_schedule_ends():
    assert BETAS[0] == 0 and math.isclose(float(BETAS[1]), 1e-4, rel_tol=1e-6)
    assert math.isclose(float(BETAS[T]), 0.02, rel_tol=1e-6)
    assert ALPHA_BAR[0] == 1 and ALPHA_BAR[T] < 1e-4


def test_closed_form_mean_and_variance():
    x0 = torch.full((50000, 2), 3.0, dtype=torch.float64)
    k = torch.full((50000,), 250)
    x = q_sample(x0, k, torch.randn(50000, 2, generator=gen(0), dtype=torch.float64))
    a = float(ALPHA_BAR[250])
    assert abs(float(x.mean()) - 3 * math.sqrt(a)) < 0.02
    assert abs(float(x.var(0).mean()) - (1 - a)) < 0.02


def test_slip_differs_only_in_the_middle():
    x0 = torch.full((4, 2), 2.0)
    noise = torch.zeros(4, 2, dtype=torch.float64)
    k = torch.tensor([1, 250, 500, 1000])
    gap = (q_sample(x0, k, noise) - q_sample_slip(x0, k, noise))[:, 0]
    assert gap[0] < 1e-3 and gap[1] > 0.35 and gap[3] < 0.02


def test_snr_is_decreasing():
    s = snr(ALPHA_BAR)
    assert bool((s[1:] < s[:-1]).all())


def test_posterior_matches_bayes():
    for k in (2, 50, 700):
        c0, ck, var = posterior(k)
        abp, b = ALPHA_BAR[k - 1], BETAS[k]
        prec = 1 / (1 - abp) + (1 - b) / b  # prior N(sqrt(abp) x0, 1 - abp), likelihood of x_k
        assert math.isclose(float(var), float(1 / prec), rel_tol=1e-9)
        assert math.isclose(float(ck), float((1 - b).sqrt() / b / prec), rel_tol=1e-9)
        assert math.isclose(float(c0), float(abp.sqrt() / (1 - abp) / prec), rel_tol=1e-9)


def test_network_interface_and_step_flag():
    x, t = torch.randn(5, 2, generator=gen(1)), torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5])
    told, blind = Denoiser(), Denoiser(use_t=False)
    assert told(x, t).shape == (5, 2)
    assert torch.allclose(blind(x, t), blind(x, torch.zeros(5)))
    assert not torch.allclose(told(x, t), told(x, torch.zeros(5)))


def test_targets_are_consistent():
    x0 = torch.randn(6, 2, generator=gen(2), dtype=torch.float64)
    noise = torch.randn(6, 2, generator=gen(3), dtype=torch.float64)
    k = torch.tensor([1, 10, 100, 300, 600, 1000])
    a = ALPHA_BAR[k].view(-1, 1)
    xk, v = q_sample(x0, k, noise), target(x0, noise, k, "v")
    assert torch.allclose(a.sqrt() * xk - (1 - a).sqrt() * v, x0, atol=1e-9)


def test_zero_guess_scores_two():
    class Zero(torch.nn.Module):
        def forward(self, x, t):
            return torch.zeros(len(x), 2)
    x0 = torch.randn(40000, 2, generator=gen(4))
    assert abs(float(loss(Zero(), x0, gen(5))) - 2) < 0.05


def test_bound_weights():
    assert math.isclose(float(WEIGHT[0] / WEIGHT[-1]), 26.7, abs_tol=0.05)
    assert bool((RATIO > 0).all()) and bool((RATIO <= 1 + 1e-12).all())
