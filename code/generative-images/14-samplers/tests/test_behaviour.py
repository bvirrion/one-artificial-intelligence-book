"""The chapter's samplers on a model with a known answer: Gaussian data of standard deviation C,
whose best noise guess is exact. No training and no cache."""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from s01_baseline import S  # noqa: E402
from s03_ddim import ddim, ddim_step  # noqa: E402
from s04_same_marginals import sigma  # noqa: E402
from s05_euler_heun import B0, B1, S_MAX, S_MIN, karras_grid, solve, t_of  # noqa: E402
from s06_time_grid import skip_high_grid, uniform_t_grid  # noqa: E402

C = 0.5


def vp_alpha_bar(t):
    return math.exp(-(B0 * t + (B1 - B0) * t * t / 2))


def exact(alpha_bar):
    """The noise guess E[eps | x] for data N(0, C^2) at the noise level alpha_bar(t)."""
    def model(x, t):
        ab = alpha_bar(float(t[0]))
        return math.sqrt(1 - ab) * x / (ab * C * C + 1 - ab)
    return model


DISCRETE = exact(lambda t: float(S.alpha_bar[round(t * S.T)]))
CONTINUOUS = exact(vp_alpha_bar)


def start(n=20000, seed=0):
    return torch.randn(n, 1, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def test_karras_grid_runs_from_the_top_to_zero():
    grid = karras_grid(5)
    assert len(grid) == 6 and math.isclose(grid[0], S_MAX) and grid[-1] == 0.0
    assert math.isclose(grid[-2], S_MIN) and grid == sorted(grid, reverse=True)
    high = skip_high_grid(20)
    assert high[0] == S_MAX and math.isclose(high[1], 2.0) and len(high) == 21
    u = uniform_t_grid(20)
    assert len(u) == 21 and u[-1] == 0.0 and u == sorted(u, reverse=True)


def test_t_of_inverts_the_noise_level():
    for s in (0.01, 1.0, 40.0, S_MAX):
        assert math.isclose(vp_alpha_bar(t_of(s)), 1 / (1 + s * s), rel_tol=1e-9)
    assert math.isclose(t_of(S_MAX), 1.0)


def test_ddim_at_eta_zero_is_an_euler_step_in_sigma():
    x = start(5)
    with torch.no_grad():
        step = ddim_step(DISCRETE, x, 600, 550, None)
    eps = DISCRETE(x, torch.full((5,), 0.6))
    euler = x / math.sqrt(float(S.alpha_bar[600])) + (sigma(550) - sigma(600)) * eps
    assert torch.allclose(step, euler * math.sqrt(float(S.alpha_bar[550])))


def test_ddim_with_an_exact_model_recovers_the_data():
    x0 = start()
    target = C * float(x0.std())  # the ODE maps N(0, 1) onto N(0, C^2) by scaling
    x = ddim(DISCRETE, x0, list(range(1000, 0, -1)), None)
    assert abs(float(x.std()) - target) < 0.005
    x = ddim(DISCRETE, x0, list(range(1000, 0, -1)), torch.Generator().manual_seed(1), eta=1.0)
    assert abs(float(x.std()) - C) < 0.01


def test_heun_converges_faster_than_euler():
    x = start(200)
    truth = x * math.sqrt(1 + S_MAX ** 2) * C / math.sqrt(C * C + S_MAX ** 2)

    def error(n, heun):
        return float((solve(CONTINUOUS, x, karras_grid(n), heun=heun) - truth).abs().max())

    assert error(101, False) < error(51, False) < error(21, False)
    assert error(51, True) < error(101, False)  # 101 calls of Heun against 101 of Euler
    assert error(101, True) < error(51, True) / 3  # second order: about 4 times smaller


def test_a_last_evaluation_at_zero_gives_nan():
    x = start(10)
    assert bool(solve(CONTINUOUS, x, karras_grid(6), heun=True, last_euler=False).isnan().all())
    assert bool(solve(CONTINUOUS, x, karras_grid(6), heun=True).isfinite().all())
