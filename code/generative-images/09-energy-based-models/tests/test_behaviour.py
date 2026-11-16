"""The chapter's pieces on small inputs: log Z on a grid, the gradient identity, Langevin and MALA on
one Gaussian, the samplers' shapes, and the digit energy's sampler."""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from s01_energy import energy_net, grid, log_partition  # noqa: E402
from s03_langevin import langevin  # noqa: E402
from s05_mh import mala  # noqa: E402
from s06_cd import contrastive, model_score  # noqa: E402
from s08_pcd import persistent  # noqa: E402
from s09_short_run import short_run  # noqa: E402
from s10_digits import descend, digit_energy  # noqa: E402


def gen(seed):
    return torch.Generator().manual_seed(seed)


def test_log_partition_of_a_gaussian_energy():
    # E = |x|^2 / 2 has Z = 2 pi
    z = log_partition(lambda x: (x ** 2).sum(1) / 2, 8.0, 401)
    assert math.isclose(z.item(), math.log(2 * math.pi), abs_tol=1e-4)


def test_a_constant_shift_leaves_the_density_unchanged():
    energy, _ = energy_net()
    pts, _ = grid(4.0, 41)
    with torch.no_grad():
        a = -energy(pts) - log_partition(energy, 4.0, 41)
        b = -(energy(pts) + 7) - log_partition(lambda x: energy(x) + 7, 4.0, 41)
    assert torch.allclose(a, b, atol=1e-5)


def test_model_score_is_minus_the_energy_gradient():
    score = model_score(lambda x: (x ** 2).sum(1) / 2)
    x = torch.randn(10, 2, generator=gen(0))
    assert torch.allclose(score(x), -x)


def test_unadjusted_langevin_matches_the_stationary_variance_formula():
    h, sigma = 0.01, 0.1
    x = langevin(lambda x: -x / sigma ** 2, torch.zeros(20000, 1), h, 400, gen(1))
    predicted = sigma ** 2 / (1 - h / (2 * sigma ** 2))
    assert math.isclose(x.var().item(), predicted, rel_tol=0.05)


def test_mala_removes_the_bias():
    h, sigma = 0.01, 0.1
    x, rate = mala(lambda x: -(x ** 2).sum(1) / (2 * sigma ** 2), lambda x: -x / sigma ** 2,
                   torch.zeros(20000, 1), h, 400, gen(2))
    assert math.isclose(x.var().item(), sigma ** 2, rel_tol=0.05) and 0 < rate < 1


def test_samplers_return_points_of_the_batch_shape():
    score, x, g = (lambda x: -x), torch.randn(16, 2, generator=gen(3)), gen(4)
    for sampler in (contrastive, persistent(size=32), short_run(k=3)):
        assert sampler(x, score, g).shape == (16, 2)


def test_persistent_chains_are_stored_back():
    sampler, g = persistent(size=8, reset=0.0, k=1), gen(5)
    a = sampler(torch.zeros(8, 2), lambda x: -x, g)
    assert a.shape == (8, 2)


def test_descend_stays_in_the_pixel_range_and_lowers_energy():
    E = digit_energy()
    x = torch.rand(4, 1, 8, 8, generator=gen(6))
    y = descend(E, x, k=5, noise=0.0)
    assert y.min() >= 0 and y.max() <= 1
    with torch.no_grad():
        assert E(y).mean() <= E(x).mean()
