"""The chapter's pieces on small inputs, without the cached DCGAN: the losses on logits, the optimal
discriminator, the JS identity, saturation, the generators' shapes and the checkerboard measure."""
import math
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from s01_1d import d_loss, g_loss, mlp  # noqa: E402
from s02_optimal import optimum  # noqa: E402
from s03_js import integrate, kl, p, q  # noqa: E402
from s04_saturate import affine_generator, gradient_norm  # noqa: E402
from s08_dcgan import Z, discriminator, generator  # noqa: E402
from s09_checker import pattern, resize_generator  # noqa: E402


class Const(nn.Module):
    """A discriminator that returns the same logit for every input."""

    def __init__(self, logit):
        super().__init__()
        self.logit = logit

    def forward(self, x):
        return torch.full((len(x), 1), self.logit) + 0 * x.sum(1, keepdim=True)


def test_losses_are_the_logistic_and_the_two_generator_losses():
    x, fake = torch.zeros(4, 1), torch.ones(4, 1)
    assert math.isclose(d_loss(Const(0.0), x, fake).item(), 2 * math.log(2), rel_tol=1e-6)
    D = Const(-3.0)
    assert math.isclose(g_loss(D, fake, saturating=True).item(), math.log(1 - 1 / (1 + math.exp(3))),
                        rel_tol=1e-5)
    assert math.isclose(g_loss(D, fake).item(), -math.log(1 / (1 + math.exp(3))), rel_tol=1e-5)


def test_the_optimum_is_a_probability_and_one_half_where_the_densities_cross():
    x = torch.linspace(-3, 3, 601).unsqueeze(1)
    d = optimum(x)
    assert torch.all((d >= 0) & (d <= 1))
    i = int(torch.argmin((d - 0.5).abs()))
    assert abs(d[i, 0] - 0.5) < 0.01 and 0.2 < x[i, 0] < 0.6


def test_value_at_the_optimum_is_two_js_minus_log_four():
    def m(x):
        return 0.5 * (p(x) + q(x))

    js = 0.5 * kl(p, m) + 0.5 * kl(q, m)
    value = integrate(lambda x: p(x) * torch.log(optimum(x)) + q(x) * torch.log(1 - optimum(x)))
    assert math.isclose(value, 2 * js - math.log(4), abs_tol=1e-6) and 0 < js < math.log(2)
    assert kl(p, p) == 0.0


def test_saturating_gradient_vanishes_against_a_confident_discriminator():
    z = torch.randn(256, 1, generator=torch.Generator().manual_seed(0))
    G = affine_generator(-6.0)
    assert G(torch.zeros(1, 1)).item() == -6.0
    D = nn.Linear(1, 1)
    with torch.no_grad():
        D.weight.fill_(5.0)
        D.bias.fill_(0.0)
    assert gradient_norm(G, D, True, z) < 1e-6 < 1.0 < gradient_norm(G, D, False, z)


def test_generators_make_28_by_28_images_in_the_unit_interval():
    z = torch.randn(3, Z, generator=torch.Generator().manual_seed(1))
    for G in (generator(3), generator(4), resize_generator()):
        x = G(z)
        assert tuple(x.shape) == (3, 1, 28, 28) and x.min() >= 0 and x.max() <= 1
    assert tuple(discriminator()(torch.rand(3, 1, 28, 28)).shape) == (3, 1)
    assert isinstance(mlp(), nn.Sequential)


def test_checkerboard_measure_is_near_one_on_noise_and_large_on_a_pattern():
    noise = torch.rand(8, 1, 28, 28, generator=torch.Generator().manual_seed(2))
    assert pattern(noise) < 1.1
    board = noise.clone()
    board[:, :, ::2, ::2] += 1.0
    assert pattern(board) > 2.0
