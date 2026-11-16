"""The chapter's pieces on small inputs: Euler-Maruyama on a process with a known answer, the
Fokker-Planck scheme's mass, the VP marginal, and the reverse and ODE drifts' signs."""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from s01_brownian import brownian  # noqa: E402
from s02_sde import euler_maruyama, ou_diffusion, ou_drift  # noqa: E402
from s03_step_size import em_bias, em_slip  # noqa: E402
from s04_fokker_planck import MIX, density, fokker_planck, l1  # noqa: E402
from s05_vp_ve import vp_alpha_bar  # noqa: E402
from s06_reverse import exact_score, reverse_drift  # noqa: E402
from s08_pf_ode import ode_drift  # noqa: E402


def gen(seed):
    return torch.Generator().manual_seed(seed)


def test_brownian_starts_at_zero_with_variance_t():
    w = brownian(16, gen(0), paths=40000)
    assert w.shape == (40000, 17) and bool((w[:, 0] == 0).all())
    assert abs(float(w[:, 8].var()) - 0.5) < 0.02


def test_euler_maruyama_without_noise_is_euler():
    start = torch.ones(3, dtype=torch.float64)
    x, _ = euler_maruyama(ou_drift, lambda t: 0.0, start, 0.0, 1.0, 10, gen(1))
    assert torch.allclose(x, torch.full((3,), 0.9 ** 10, dtype=torch.float64))


def test_backwards_steps_have_positive_variance():
    start = torch.zeros(40000, dtype=torch.float64)
    x, _ = euler_maruyama(lambda x, t: 0 * x, lambda t: 1.0, start, 1.0, 0.0, 4, gen(2))
    assert abs(float(x.var()) - 1.0) < 0.03


def test_ou_reaches_its_stationary_law():
    start = torch.full((40000,), 3.0, dtype=torch.float64)
    x, _ = euler_maruyama(ou_drift, ou_diffusion, start, 0.0, 8.0, 800, gen(3))
    assert abs(float(x.mean())) < 0.03 and abs(float(x.var()) - 1) < 0.03


def test_em_bias_shrinks_and_slip_loses_variance():
    assert abs(em_bias(64)) < abs(em_bias(32)) < abs(em_bias(16))
    assert float(em_slip(100, gen(4), paths=20000).var()) < 0.02


def test_fokker_planck_keeps_mass():
    p = fokker_planck(density(MIX), 0.05, 1e-4)
    assert abs(float(p.sum()) * 0.02 - 1) < 1e-9 and l1(p, p) == 0


def test_vp_alpha_bar_ends():
    assert vp_alpha_bar(0.0) == 1 and vp_alpha_bar(1.0) < 1e-4


def test_reverse_drifts_point_to_the_mode():
    x = torch.tensor([-0.5, -1.5], dtype=torch.float64)  # either side of the left mode at -1
    s = exact_score(x, 0.01)
    assert s[0] < 0 < s[1]
    # run with dt < 0: a drift d moves x by -d |dt|, so a point right of the mode needs d > 0
    assert reverse_drift(x, 0.01)[0] > 0 and ode_drift(x, 0.01)[0] > 0
    gap = reverse_drift(x, 0.5) - ode_drift(x, 0.5)  # the extra half of the score term
    assert torch.allclose(gap, -0.5 * (0.1 + 19.9 * 0.5) * exact_score(x, 0.5))
    assert math.isclose(vp_alpha_bar(0.5), math.exp(-2.5375))
