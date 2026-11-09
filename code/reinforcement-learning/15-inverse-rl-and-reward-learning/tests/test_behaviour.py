"""The grid, the trap, feature counts, maximum entropy, the preference loss, clips and the fooled rater, with the
mutants each test must catch."""
from pathlib import Path

import numpy as np
import pytest
import torch
from lab.rl_preferences import pairwise_preference_loss, preference_accuracy

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step, edits=()):
    """A step's definitions: its text above its last block, with edits."""
    text = (STEPS / step).read_text(encoding="utf8").rsplit("\n\n\n", 1)[0]
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    names = {"__file__": str(STEPS / step)}
    exec(text, names)
    return names


def grid(step="s04_maxent.py", edits=()):
    ns = load(step, edits)
    phi = ns["features"](ns["make_map"](0))
    starts = np.random.default_rng(0).choice(63, 20, replace=False)
    return ns, phi, starts, ns["demonstrate"](phi @ ns["TRUE_W"], starts)


def test_walls_keep_the_walker_and_the_goal_is_absorbing_without_features():
    ns, phi, _, demos = grid()
    nxt = ns["NEXT"]
    assert nxt[0, 0] == 0 and nxt[0, 2] == 0 and nxt[0, 1] == 8 and nxt[0, 3] == 1
    assert (nxt[63] == 63).all() and not phi[63].any() and (phi[:63].sum(1) == 1).all()
    assert all(path[-1] == 63 for path in demos)


def test_the_zero_reward_explains_everything_and_grass_first_does_not():
    ns, phi, _, demos = grid("s02_trap.py")
    assert ns["explains"](np.zeros(64), demos) and ns["explains"](phi @ (3 * ns["TRUE_W"]), demos)
    assert not ns["explains"](phi @ np.array([-0.3, -0.1, -1.0]), demos)


def test_visitation_is_one_walk_per_step():
    ns, phi, starts, _ = grid()
    d = ns["visitation"](ns["soft_policy"](phi @ ns["TRUE_W"]), starts)
    assert np.allclose(d.sum(1), 1.0)


def test_mutant_unnormalised_visitation_is_caught():
    ns, phi, starts, _ = grid(edits=[("np.bincount(starts, minlength=SIZE * SIZE) / len(starts)",
                                     "np.bincount(starts, minlength=SIZE * SIZE)")])
    d = ns["visitation"](ns["soft_policy"](phi @ ns["TRUE_W"]), starts)
    assert not np.allclose(d.sum(1), 1.0)


def test_the_soft_policy_is_a_distribution_and_the_gradient_is_the_likelihood_s():
    ns, phi, starts, demos = grid()
    nxt = ns["NEXT"]

    def loglik(w):
        policy = ns["soft_policy"](phi @ w)
        return np.mean([sum(np.log(policy[t, s, nxt[s] == s2].sum()) for t, (s, s2) in enumerate(zip(p, p[1:], strict=False)))
                        for p in demos])

    w = np.array([-0.5, -1.0, -2.0])
    assert np.allclose(ns["soft_policy"](phi @ w).sum(2), 1.0)
    grad = ns["expert_counts"](demos, phi) - ns["visitation"](ns["soft_policy"](phi @ w), starts).sum(0) @ phi
    numeric = [(loglik(w + 1e-5 * e) - loglik(w - 1e-5 * e)) / 2e-5 for e in np.eye(3)]
    assert np.allclose(grad, numeric, atol=1e-4)


def test_maxent_closes_the_gap_and_orders_the_terrains():
    ns, phi, starts, demos = grid()
    *_, (_, w, gap) = ns["maxent_irl"](demos, phi, starts, steps=500)
    assert np.abs(gap).max() < 0.1 and w[0] > w[1] > w[2]


def test_the_preference_loss_is_bradley_terry_with_a_floor():
    d = torch.tensor([-3.0, 0.0, 2.0], dtype=torch.float64)
    y = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float64)
    plain = torch.nn.functional.binary_cross_entropy_with_logits(d, y)
    assert torch.isclose(pairwise_preference_loss(d, torch.zeros_like(d), y, epsilon=0.0), plain)
    big = pairwise_preference_loss(torch.tensor([400.0]), torch.tensor([0.0]), torch.tensor([0.0]), epsilon=0.1)
    assert torch.isclose(big, -torch.log(torch.tensor(0.05)), atol=1e-4)


def test_mutant_loss_in_probability_space_overflows():
    def naive(a, b, y, epsilon=0.0):
        p = (1 - epsilon) * torch.sigmoid(a - b) + epsilon / 2
        return -(y * torch.log(p) + (1 - y) * torch.log(1 - p)).mean()

    args = (torch.tensor([200.0]), torch.tensor([0.0]), torch.tensor([0.0]))
    assert torch.isfinite(pairwise_preference_loss(*args, epsilon=0.0))
    assert not torch.isfinite(naive(*args))


def test_a_constant_changes_nothing_on_clips_of_equal_length():
    r = torch.randn(2, 6, 25, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    y = torch.tensor([1.0, 0.0, 0.5, 1.0, 0.0, 1.0], dtype=torch.float64)
    base = pairwise_preference_loss(r[0].sum(1), r[1].sum(1), y)
    assert torch.isclose(base, pairwise_preference_loss((r[0] + 2).sum(1), (r[1] + 2).sum(1), y))
    assert not torch.isclose(base, pairwise_preference_loss((r[0] + 2).sum(1), (r[1, :, :20] + 2).sum(1), y))


def test_accuracy_ignores_ties():
    acc = preference_accuracy(torch.tensor([2.0, 0.0, 5.0]), torch.tensor([1.0, 1.0, 0.0]), torch.tensor([1.0, 1.0, 0.5]))
    assert acc == pytest.approx(0.5)


def test_the_rater_prefers_the_larger_return_and_errs_at_the_rate_given():
    ns = load("s06_preferences.py")
    a, b = np.zeros((4000, 3)), np.ones((4000, 3))
    assert (ns["rater"](b, a, np.random.default_rng(0)) == 1).all()
    wrong = 1 - ns["rater"](b, a, np.random.default_rng(0), error=0.3)
    assert 0.12 < wrong.mean() < 0.18


def test_clips_come_from_one_episode_each():
    ns = load("s07_loop.py")
    t, envs = 50, 8
    obs = np.stack([np.stack([np.full(3, 100 * e + s) for e in range(envs)]) for s in range(t)])
    o, r = ns["clips"](obs, obs[..., 0])
    assert o.shape == (16, 25, 3) and (np.diff(o[:, :, 0], axis=1) == 1).all() and (r == o[..., 0]).all()


def test_mutant_clips_without_the_transpose_mix_episodes():
    ns = load("s07_loop.py", [("obs.transpose(1, 0, 2).reshape(-1, SEGMENT, 3)", "obs.reshape(-1, SEGMENT, 3)")])
    obs = np.stack([np.stack([np.full(3, 100 * e + s) for e in range(8)]) for s in range(50)])
    o, _ = ns["clips"](obs, obs[..., 0])
    assert not (np.diff(o[:, :, 0], axis=1) == 1).all()


def test_the_fooled_rater_likes_a_fast_spin():
    ns = load("s08_fooled.py")
    at_rest_on_top, spinning_below = np.array([[1.0, 0.0, 0.0]]), np.array([[-1.0, 0.0, 8.0]])
    assert ns["looks_good"](spinning_below)[0] > ns["looks_good"](at_rest_on_top)[0]
