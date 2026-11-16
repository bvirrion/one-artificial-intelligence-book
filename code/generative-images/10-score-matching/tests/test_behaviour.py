"""The chapter's pieces on small inputs: the objectives on a Gaussian, where the true score is
known, the noise-conditional network's shapes and annealed sampling's interface."""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from s01_true_score import RING, nearest  # noqa: E402
from s03_implicit import implicit  # noqa: E402
from s04_sliced import sliced  # noqa: E402
from s05_dsm import dsm  # noqa: E402
from s07_one_level import langevin  # noqa: E402
from s09_levels import SIGMAS, NoiseConditional  # noqa: E402
from s10_annealed import annealed  # noqa: E402
from s11_digits import DigitScore  # noqa: E402


def gen(seed):
    return torch.Generator().manual_seed(seed)


class Linear(torch.nn.Module):
    """s(x) = -a x, the score of N(0, I / a)."""

    def __init__(self, a):
        super().__init__()
        self.a = torch.nn.Parameter(torch.tensor(a))

    def forward(self, x):
        return -self.a * x


def test_nearest_is_zero_on_a_centre():
    assert nearest(RING.means[:2].float()).abs().max() < 1e-6


def test_implicit_objective_is_lowest_at_the_true_score():
    x = torch.randn(20000, 2, generator=gen(0))  # N(0, I): the true score is -x
    values = [implicit(Linear(a), x.clone(), gen(1)).item() for a in (0.5, 1.0, 2.0)]
    assert values[1] < values[0] and values[1] < values[2]
    assert math.isclose(values[1], -2 + 1, abs_tol=0.05)  # tr = -2, |s|^2 / 2 = 1


def test_sliced_matches_implicit_on_average():
    x = torch.randn(20000, 2, generator=gen(2))
    a, b = implicit(Linear(1.5), x.clone(), gen(3)).item(), sliced(Linear(1.5), x.clone(), gen(4)).item()
    assert math.isclose(a, b, abs_tol=0.1)


def test_dsm_loss_is_smallest_at_the_blurred_score():
    x, sigma = torch.randn(20000, 2, generator=gen(5)), 0.5  # blurred: N(0, 1.25 I)
    loss = dsm(sigma)
    values = [loss(Linear(a), x, gen(6)).item() for a in (0.5, 1 / 1.25, 1.0)]
    assert values[1] < values[0] and values[1] < values[2]


def test_langevin_on_a_gaussian():
    x = langevin(lambda y: -y, torch.zeros(20000, 1), 0.001, 3000, gen(7))
    assert math.isclose(x.var().item(), 1.0, rel_tol=0.05)


def test_noise_conditional_shapes_and_levels():
    model = NoiseConditional()
    x = torch.randn(5, 2)
    assert model(x, 0.5).shape == (5, 2) and model(x, torch.full((5, 1), 0.5)).shape == (5, 2)
    assert math.isclose(SIGMAS[0].item(), 3.0, rel_tol=1e-6) and len(SIGMAS) == 10
    assert torch.all(SIGMAS[1:] < SIGMAS[:-1])
    assert DigitScore()(torch.rand(3, 64), 0.1).shape == (3, 64)


def test_annealed_with_an_exact_score_lands_on_the_ring():
    def exact(y, s):
        return RING.convolved(s).score(y)
    x = annealed(exact, 6 * torch.rand(2000, 2, generator=gen(8)) - 3, gen(9), steps=50)
    assert nearest(x).median() < 0.3
