"""The estimators, the theorem and the failure modes of the chapter, with mutants each test must catch."""
from pathlib import Path

import numpy as np
import pytest
import torch

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step, stop):
    names = {}
    exec((STEPS / step).read_text(encoding="utf8").split(stop)[0], names)
    return names


ARMS = load("s08_action_baseline.py", "\n\nrng = np.random")
MDP = load("s03_theorem.py", "\n\ntheta = np.random")
PG = load("s07_variance.py", '\n\nprint("total')
NAN = load("s10_nan.py", "\n\nlayer = torch")
ENT = load("s11_entropy.py", '\n\nprint(f"')


def test_sampled_gradient_is_unbiased_and_baseline_keeps_it():
    rng, theta = np.random.default_rng(1), np.array([2.0, 0.0])
    exact = ARMS["exact_gradient"](theta)
    for b in (lambda a: 0.0, lambda a: 1.5):
        est = ARMS["sampled_gradient"](theta, 400000, rng, b)
        assert np.allclose(est, exact, atol=0.01)


def test_mutant_action_baseline_kills_the_gradient():
    rng, theta = np.random.default_rng(1), np.array([2.0, 0.0])
    est = ARMS["sampled_gradient"](theta, 400000, rng, lambda a: ARMS["MEANS"][a])
    assert np.abs(est).max() < 0.01 < np.abs(ARMS["exact_gradient"](theta)).max()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_theorem_matches_finite_differences(seed):
    theta = np.random.default_rng(seed).normal(size=(3, 2))
    assert np.abs(MDP["theorem"](theta) - MDP["finite_differences"](theta)).max() < 1e-6


def test_mutant_undiscounted_visits_are_wrong():
    theta = np.random.default_rng(0).normal(size=(3, 2))
    pi, p_pi, v, q = MDP["solve"](theta)
    d = np.linalg.inv(np.eye(3) - p_pi)[0]
    assert np.abs(d[:, None] * pi * (q - v[:, None]) - MDP["finite_differences"](theta)).max() > 0.05


def test_returns_to_go_and_whole():
    r = np.array([[1.0, 1.0], [1.0, 0.0], [1.0, 0.0]])
    assert PG["discounted"](r)[:, 0].tolist() == [3.0, 2.0, 1.0]
    assert PG["weights"](r)[:, 1].tolist() == [1.0, 1.0, 1.0]


def test_rollout_masks_end_with_the_episode():
    torch.manual_seed(0)
    policy = torch.nn.Sequential(torch.nn.Linear(4, 2))
    s, a, r, alive = PG["rollout"](policy, np.random.default_rng(0))
    lengths = alive.sum(axis=0)
    assert s.shape[:2] == a.shape == r.shape == alive.shape and r.sum(axis=0).tolist() == lengths.tolist()
    assert all(alive[: n, i].all() and not alive[n:, i].any() for i, n in enumerate(lengths))


def test_gradient_points_the_way_of_the_weights():
    torch.manual_seed(0)
    policy = torch.nn.Sequential(torch.nn.Linear(4, 2))
    s, a = np.zeros((1, 4), np.float32), np.array([1])
    before = torch.softmax(policy(torch.zeros(1, 4)), dim=1)[0, 1].item()
    g = torch.as_tensor(PG["gradient"](policy, s, a, np.array([1.0])))
    with torch.no_grad():
        torch.nn.utils.vector_to_parameters(torch.nn.utils.parameters_to_vector(policy.parameters()) + g,
                                            policy.parameters())
        assert torch.softmax(policy(torch.zeros(1, 4)), dim=1)[0, 1].item() > before


def test_column_returns_broadcast_to_a_square():
    logp, g = torch.zeros(5), torch.zeros(5)
    assert (logp * g).shape == (5,) and (logp * g[:, None]).shape == (5, 5)


def test_entropy_from_probs_is_nan_and_from_logits_is_not():
    logits = torch.tensor([[0.0, 120.0]])
    assert torch.isnan(NAN["entropy_from_probs"](logits)).all()
    assert NAN["entropy_from_logits"](logits).item() == pytest.approx(0.0, abs=1e-6)
    assert torch.softmax(torch.tensor([0.0, 104.0]), 0)[0].item() == 0.0 < torch.softmax(torch.tensor([0.0, 103.0]), 0)[0].item()


def test_entropy_bonus_helps_and_too_much_prevents_commitment():
    shares = {b: np.mean(ENT["run"](b)[0].argmax(axis=1) == ENT["ARMS"] - 1) for b in (0.0, 0.05)}
    assert shares[0.05] > shares[0.0] + 0.05
    assert np.median(ENT["run"](0.2)[1]) > 0.5 > np.median(ENT["run"](0.0)[1])
