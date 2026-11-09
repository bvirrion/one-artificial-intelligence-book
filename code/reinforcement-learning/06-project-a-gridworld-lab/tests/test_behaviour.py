"""The lab's modules and the chapter's checks, with mutants each test must catch."""
import random
from pathlib import Path

import numpy as np
import pytest
from lab.rl_envs import CliffWalk, GridWorld
from lab.rl_stats import bootstrap_ci, curve_band, iqm, run_seeds

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step, stop):
    names = {}
    exec((STEPS / step).read_text(encoding="utf8").split(stop)[0], names)
    return names


LAB = load("s06_acceptance.py", '\n\nMETHODS = ("mc"')
BUGS = load("s08_reward_bugs.py", "\n\ngamma = 0.9\ntruth")
SHAPE = load("s10_shaping.py", '\n\nGOALS = {"cliff"')
check_arrays, gap, solve, train, grids = (LAB[k] for k in ("check_arrays", "gap", "solve", "train", "grids"))


def test_interface():
    env = GridWorld(2, 2, rewards={(1, 1): 1.0}, limit=3)
    assert env.reset(0) == 0
    assert env.step(1) == (1, 0.0, False, False, {})
    assert env.step(2) == (3, 1.0, True, False, {})
    env = GridWorld(2, 2, rewards={(1, 1): 1.0}, limit=2)
    env.reset(0)
    env.step(0)
    assert env.step(0)[3] is True


def test_walls_and_traps():
    env = GridWorld(1, 3, walls=[(0, 1)], rewards={(0, 2): 1.0})
    assert env.land(0, 1)[0] == 0
    env = GridWorld(1, 3, traps={(0, 1): -5.0}, start=(0, 0))
    assert env.land(0, 1) == (0, -5.0, False)


def test_cliff_matches_chapter_five():
    env = CliffWalk()
    assert env.land(36, 1) == (36, -100.0, False)
    assert env.land(35, 2) == (47, -1.0, True)
    q = solve(env, 1.0)[0] if False else solve(env, 0.999)[0]
    assert int(np.argmax(q[36])) == 0


def test_arrays_are_stochastic_matrices():
    for name, (env, _) in grids().items():
        P, r, terminal = env.arrays()
        assert np.allclose(P.sum(axis=2), 1.0), name
        assert r[terminal].sum() == 0.0


def test_arrays_match_samples_and_catch_mutants():
    env = GridWorld(**BUGS["LEDGE"])
    env.reset(0)
    assert check_arrays(env, 50) < 0.001
    for bugged in (BUGS["PaidOnLeaving"], BUGS["WrongSign"]):
        env = bugged(**BUGS["LEDGE"])
        env.reset(0)
        assert check_arrays(env, 20) > 0.5
    env = BUGS["NoSlipInModel"](**dict(BUGS["LEDGE"], slip=0.5))
    env.reset(0)
    assert check_arrays(env, 200) > 0.1


def test_gap_at_both_ends():
    env, gamma = grids()["cliff"]
    q = solve(env, gamma)[0]
    assert gap(env, q, gamma) == pytest.approx(0.0, abs=1e-9)
    assert gap(env, np.zeros_like(q), gamma) == pytest.approx(87.7521, abs=1e-3)


@pytest.mark.parametrize("seed", range(3))
def test_q_learning_on_cliff_reaches_zero(seed):
    env, gamma = grids()["cliff"]
    assert gap(env, train(env, "q", seed, gamma)[0], gamma) < 0.01


def test_random_table_fails():
    env, gamma = grids()["cliff"]
    gaps = [gap(env, np.random.default_rng(seed).normal(size=(48, 4)), gamma) for seed in range(5)]
    assert min(gaps) > 5.0


def test_on_policy_route():
    env, gamma = grids()["cliff"]
    assert gap(env, train(env, "sarsa", 0, gamma)[0], gamma) == pytest.approx(3.4578, abs=0.01)


def test_gamma_twice_flips_two_prizes_only():
    env = GridWorld(5, 5, walls=[(1, 1), (2, 1), (3, 1)], rewards={(0, 2): 0.3, (4, 4): 1.0}, cost=-0.02, limit=200)
    twice = load("s07_gamma_twice.py", "\n\nTWO_PRIZES = ")
    twice["td_target"] = twice["td_target_twice"]
    gaps = [gap(env, twice["train"](env, "q", seed, 0.9)[0], 0.9) for seed in range(5)]
    assert np.median(gaps) == pytest.approx(0.1240, abs=0.002)


def test_paid_on_leaving_jumps():
    truth = BUGS["GridWorld"](**BUGS["LEDGE"])
    q = BUGS["train"](BUGS["PaidOnLeaving"](**BUGS["LEDGE"]), "q", 0, 0.9)[0]
    assert BUGS["ending"](truth, q) == "1 moves, paid -10.0"


def test_potential_shift_and_closer_cycle():
    env, gamma = grids()["prizes"]
    q = solve(env, gamma)[0]
    bonus, phi = SHAPE["potential_bonus"](env, 24, gamma)
    shaped = solve(SHAPE["Shaped"](env, bonus), gamma)[0]
    live = np.flatnonzero(~env.arrays()[2])
    assert max(abs(shaped[s, a] + phi(s) - q[s, a]) for s in live for a in range(4)) < 1e-8
    assert gap(env, shaped, gamma) == pytest.approx(0.0, abs=1e-9)
    closer = solve(SHAPE["Shaped"](env, SHAPE["closer_bonus"](env, 24)), gamma)[0]
    assert gap(env, closer, gamma) == pytest.approx(0.4783, abs=1e-3)


def test_stats():
    assert iqm([0, 0, 0, 0.1, 0.2, 0.3, 5, 87]) == pytest.approx(0.15)
    low, high = bootstrap_ci([1.0] * 10)
    assert low == high == 1.0
    assert run_seeds(lambda s: s * 2, range(3)) == [0, 2, 4]
    median, low, high = curve_band([[0, 0], [1, 2], [2, 4]])
    assert median.tolist() == [1, 2] and low.tolist() == [0.5, 1] and high.tolist() == [1.5, 3]


def test_seeded_runs_repeat():
    env, gamma = grids()["lake"]
    assert train(env, "q", 3, gamma)[1] == train(env, "q", 3, gamma)[1]
    assert random.Random(0).random() == random.Random(0).random()
