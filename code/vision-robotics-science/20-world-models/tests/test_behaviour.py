"""The chapter's machinery without a trained model: the pictures, the recorded episodes, the
world model's shapes and loss terms, the KL term, the lambda-returns and the planner."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import dream  # noqa: E402
import metrics  # noqa: E402
import models  # noqa: E402
import pendpix  # noqa: E402
import plan  # noqa: E402
from lab.rl_control import swing  # noqa: E402


def test_the_upright_rod_is_drawn_above_the_pivot():
    p = pendpix.picture(0.0)
    assert p.shape == (32, 32) and p.dtype == np.float32 and 0 <= p.min() and p.max() <= 1
    assert p[:16].sum() > 10 * p[17:].sum()                     # angle 0 is up
    down = pendpix.picture(np.pi)
    assert np.allclose(down, p[::-1], atol=1e-5)                # the picture's mirror


def test_recorded_episodes_follow_the_pendulum():
    d = pendpix.record(n=3, steps=20, seed=5)
    assert d["pictures"].shape == (3, 21, 32, 32) and d["torques"].shape == (3, 20)
    state, reward = swing(d["states"][:, 0].astype(float), d["torques"][:, 0])
    assert np.allclose(state, d["states"][:, 1], atol=1e-5)
    assert np.allclose(reward, d["rewards"][:, 0], atol=1e-4)
    assert np.all(d["torques"][:, :5] == d["torques"][:, :1])   # held for 5 steps


def test_distractors_only_add_brightness():
    plain = pendpix.record(n=2, steps=10, seed=1)["pictures"]
    busy = pendpix.record(n=2, steps=10, seed=1, distract=True)["pictures"]
    assert busy.dtype == np.float32 and np.all(busy >= plain) and busy.sum() > plain.sum()


@pytest.mark.parametrize("kind", ["deterministic", "stochastic", "latent", "variance"])
def test_every_world_model_gives_its_terms_and_imagines(kind):
    torch.manual_seed(0)
    world, g = models.World(kind), torch.Generator().manual_seed(0)
    episodes = pendpix.record(n=4, steps=30, seed=2)
    pics, acts, rews = models.windows(episodes, g, 3)
    assert pics.shape == (3, models.SPAN + 2, 32, 32) and acts.shape == (3, models.SPAN + 1)
    terms = world.loss(pics, acts, rews, g)
    want = {"deterministic": {"reward", "picture", "prediction"},
            "stochastic": {"reward", "picture", "prediction", "kl"},
            "latent": {"reward", "prediction"}, "variance": {"reward", "prediction", "variance"}}
    assert set(terms) == want[kind] and all(torch.isfinite(v) for v in terms.values())
    z = world.posterior(pics[:, :2])[0]
    assert world.imagine(z, acts[:, :7]).shape == (3, 7, models.LATENT)


def test_the_kl_term_is_the_kl_between_two_gaussians():
    g = torch.Generator().manual_seed(0)
    qm, qs, pm, ps = (torch.randn(5, generator=g) for _ in range(4))
    ours = ps - qs + (qs.exp() ** 2 + (qm - pm) ** 2) / (2 * ps.exp() ** 2) - 0.5
    q, p = torch.distributions.Normal(qm, qs.exp()), torch.distributions.Normal(pm, ps.exp())
    assert torch.allclose(ours, torch.distributions.kl_divergence(q, p), atol=1e-5)


def test_lambda_returns_with_lambda_one_are_discounted_sums():
    rewards, values = torch.tensor([[1.0, 2.0, 3.0, 0.0]]), torch.tensor([[0.0, 0.0, 0.0, 5.0]])
    out = dream.lambda_returns(rewards, values, gamma=0.5, lam=1.0)
    assert torch.allclose(out, torch.tensor([[1 + 1 + 0.75 + 0.625, 2 + 1.5 + 1.25, 3 + 2.5]]))


def test_the_planner_returns_a_plan_within_the_torque_limit():
    torch.manual_seed(0)
    world = models.World("stochastic").eval()
    two = pendpix.pictures([3.0, 3.1])
    torques, promised = plan.best(world, two, torch.Generator().manual_seed(0), horizon=6,
                                  candidates=30, iterations=2, top=5)
    assert torques.shape == (6,) and np.abs(torques).max() <= 2 and np.isfinite(promised)


def test_the_metrics():
    a = np.zeros((2, 32, 32))
    b = np.ones((2, 32, 32))
    assert metrics.error(a, b) == 1.0 and metrics.sharpness(b) == 1.0
    assert metrics.sharpness(pendpix.pictures([0.0, 1.0])) == pytest.approx(1.0)
