"""The chapter's pieces without training: the hand-written field, the crossing count, the
exact marginal velocity against Tweedie's formula, the exact field's loss, the samplers."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from s01_velocity import M0, S0, velocity  # noqa: E402
from s03_paths import crossings, path  # noqa: E402
from s04_cfm import RING, cfm_loss  # noqa: E402
from s05_floor import batch, marginal_velocity  # noqa: E402
from s07_sample import sample  # noqa: E402


def gen(seed):
    return torch.Generator().manual_seed(seed)


def test_hand_written_field_reaches_its_target():
    x = torch.randn(20000, 2, generator=gen(0), dtype=torch.float64)
    x = sample(lambda x, t: velocity(x, float(t[0])), x, 200)
    assert torch.allclose(x.mean(0), M0, atol=0.02)
    assert abs(float(x.std(0).mean()) - S0) < 0.01


def test_crossings_counts_an_x_and_not_parallels():
    a = torch.tensor([[0.0, 0.0], [0.0, 1.0], [5.0, 5.0]])
    b = torch.tensor([[1.0, 1.0], [1.0, 0.0], [6.0, 5.0]])
    assert crossings(a, b) == 1
    xt, v = path(a, b, torch.tensor([0.0, 0.5, 1.0]))
    assert torch.equal(xt[0], a[0]) and torch.equal(xt[2], b[2]) and torch.equal(v, b - a)


def test_marginal_velocity_matches_tweedie():
    x = torch.randn(500, 2, generator=gen(1), dtype=torch.float64) * 1.5
    for t in (0.2, 0.5, 0.8):
        score = RING.scaled(1 - t, t).score(x)  # x_t = (1 - t) x0 + t noise
        tweedie = -(x + t * score) / (1 - t)
        assert torch.allclose(marginal_velocity(x, torch.full((500,), t)), tweedie, atol=1e-8)


def test_exact_field_scores_the_floor_and_a_zero_field_more():
    xt, t, v = batch(100000, 2)
    floor = float(((v - marginal_velocity(xt, t)) ** 2).mean())

    def exact(x, t):
        return marginal_velocity(x, t).float()

    loss = float(cfm_loss(exact, RING.sample(100000, gen(3)), gen(4)))
    assert abs(loss - floor) < 0.02 and 1.5 < floor < 2.0
    assert float(cfm_loss(lambda x, t: 0 * x, RING.sample(100000, gen(3)), gen(4))) > loss + 1


def test_heun_is_exact_on_a_linear_field():
    x = torch.randn(10, 2, generator=gen(5), dtype=torch.float64)
    out = sample(lambda x, t: -x * 0 + 1.0, x, 3, heun=True)  # dx/dt = 1 from t = 1 to 0
    assert torch.allclose(out, x - 1)
