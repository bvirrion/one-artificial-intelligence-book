"""The returns, the lab's gae and the exact MDP of the chapter, with mutants each test must catch."""
from pathlib import Path

import numpy as np
import pytest
import torch
from lab.rl_ppo import gae

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step, stop):
    names = {}
    exec((STEPS / step).read_text(encoding="utf8").split(stop)[0], names)
    return names


A2C = load("s01_a2c.py", '\n\nprint("A2C')
MASK = load("s02_mask.py", '\n\nprint("A2C')
EXACT = load("s03_exact.py", '\n\nprint("GAE')

# one cart, a five-move window, a fall on the third move (exercise 6)
REWARDS = np.ones((5, 1))
NEXT_VALUES = np.array([[80.0], [70.0], [90.0], [95.0], [94.0]])
TERMINATED = np.array([[0], [0], [1], [0], [0]])


def test_returns_to_go_stop_at_the_fall():
    g = A2C["returns_to_go"](REWARDS, NEXT_VALUES, TERMINATED, TERMINATED.astype(bool))
    assert np.allclose(g[:, 0], [1 + 0.99 * 1.99, 1.99, 1.0, 1 + 0.99 * 94.06, 94.06])


def test_mutant_shifted_mask_values_the_fall():
    g = MASK["returns_to_go"](REWARDS, NEXT_VALUES, TERMINATED, TERMINATED.astype(bool))
    assert g[2, 0] == pytest.approx(90.1) and g[3, 0] == pytest.approx(1.0)


def random_rollout(seed, t=40, n=6):
    gen = torch.Generator().manual_seed(seed)
    r, v, nv = (torch.randn(t, n, generator=gen) for _ in range(3))
    term = torch.rand(t, n, generator=gen) < 0.1
    ends = term | (torch.rand(t, n, generator=gen) < 0.05)
    return r, v, nv, term, ends


def slow_gae(r, v, nv, term, ends, gamma, lam):
    """Column by column, step by step: the definition, with no vector tricks."""
    out = torch.zeros_like(r)
    for j in range(r.shape[1]):
        for t in range(r.shape[0]):
            total, k = 0.0, t
            while True:
                delta = r[k, j] + gamma * (0.0 if term[k, j] else nv[k, j]) - v[k, j]
                total += (gamma * lam) ** (k - t) * delta
                if ends[k, j] or k == r.shape[0] - 1:
                    break
                k += 1
            out[t, j] = total
    return out


@pytest.mark.parametrize("lam", [0.0, 0.5, 0.95, 1.0])
def test_gae_matches_the_definition(lam):
    r, v, nv, term, ends = random_rollout(0)
    adv, ret = gae(r, v, nv, term, ends, 0.9, lam)
    assert torch.allclose(adv, slow_gae(r, v, nv, term, ends, 0.9, lam), atol=1e-5)
    assert torch.allclose(ret, adv + v)


def test_mutant_trace_through_ends_differs():
    r, v, nv, term, ends = random_rollout(1)
    right = gae(r, v, nv, term, ends, 0.9, 0.95)[0]
    wrong = gae(r, v, nv, term, torch.zeros_like(ends), 0.9, 0.95)[0]
    assert (right - wrong).abs().max() > 0.1


def test_mutant_bootstrap_through_termination_differs():
    r, v, nv, term, ends = random_rollout(2)
    right = gae(r, v, nv, term, ends, 0.9, 0.0)[0]
    wrong = gae(r, v, nv, torch.zeros_like(term), ends, 0.9, 0.0)[0]
    assert torch.equal(right[~term], wrong[~term]) and (right[term] - wrong[term]).abs().min() > 0


def test_exact_bias_vanishes_at_lambda_one():
    err = EXACT["expected_gae"](1.0) - EXACT["A"][0]
    assert abs(err[0] - err[1]) < 1e-9
    err0 = EXACT["expected_gae"](0.0) - EXACT["A"][0]
    assert abs(err0[0] - err0[1]) > 0.5  # the mutant end: a critic wrong by about 2 biases lambda 0


def test_sampled_gae_has_the_exact_mean():
    for a in (0, 1):
        assert EXACT["sampled_gae"](0.5, a).mean() == pytest.approx(EXACT["expected_gae"](0.5)[a], abs=0.05)


def test_a2c_runs_a_few_windows():
    curve = A2C["train"](0, steps=4096)
    assert curve.ndim == 2 and curve.shape[1] == 2 and (curve[:, 1] >= 1).all()
