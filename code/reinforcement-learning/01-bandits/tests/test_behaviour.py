"""What the chapter claims, within tolerances, over many runs: this is what CI checks."""
from pathlib import Path

import numpy as np
import pytest

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step="s13_thompson.py", stop="\narms = np.array"):
    names = {}
    exec((STEPS / step).read_text(encoding="utf8").split(stop)[0], names)
    return names


f = load()


def uniform_arms(runs=500, arms=10, seed=1):
    return np.random.default_rng(seed).uniform(0.0, 1.0, size=(runs, arms))


def final(means, choose, pulls=400, seed=2, **kw):
    chosen, _ = f["play"](means, choose, pulls, np.random.default_rng(seed), **kw)
    return f["regret"](means, chosen)[:, -1].mean(), chosen


def test_regret_is_zero_for_the_oracle_and_counts_every_gap():
    means = uniform_arms(10)
    best = means.argmax(axis=1)
    assert f["regret"](means, np.tile(best[:, None], (1, 50)))[:, -1].max() == 0
    worst = means.argmin(axis=1)
    got = f["regret"](means, np.tile(worst[:, None], (1, 50)))[:, -1]
    assert np.allclose(got, 50 * (means.max(axis=1) - means.min(axis=1)))


def test_greedy_is_trapped_and_mostly_never_touches_the_best_arm():
    means = uniform_arms(2000)
    _, chosen = final(means, f["greedy"])
    never = ((chosen == means.argmax(axis=1)[:, None]).sum(axis=1) == 0).mean()
    assert 0.6 < never < 0.9


def test_epsilon_greedy_has_a_linear_floor():
    means = uniform_arms(500)
    eps = 0.1
    chosen, _ = f["play"](means, f["epsilon_greedy"](eps), 3000, np.random.default_rng(3))
    total = f["regret"](means, chosen)
    slope = (total[:, -1] - total[:, 1500]).mean() / 1499
    floor = eps * (means.max(axis=1) - means.mean(axis=1)).mean()
    assert slope > 0.95 * floor


def test_incremental_mean_equals_the_sample_mean():
    rewards = np.random.default_rng(0).random(5000)
    q = 0.0
    for n, r in enumerate(rewards, start=1):
        q += (r - q) / n
    assert abs(q - rewards.mean()) < 1e-12


def test_ucb1_pulls_every_arm_once_first():
    means = uniform_arms(50)
    _, chosen = final(means, f["ucb1"], pulls=10)
    assert all(len(set(run)) == 10 for run in chosen)


def test_mutant_guarded_ucb_never_leaves_its_first_arm_with_base_pay():
    g = load("s11_guarded.py", "\nrng = np.random.default_rng(1)")
    means = uniform_arms(50)
    rng = np.random.default_rng(4)
    guarded, _ = g["play"](means, g["ucb1"], 600, rng, base=4.0)
    forced, _ = g["play"](means, g["forced"], 600, rng, base=4.0)
    assert all(len(set(run)) == 1 for run in guarded)
    assert all(len(set(run)) == 10 for run in forced)


def test_raw_division_tries_arms_in_order_by_accident():
    g = load("s10_no_first_pull.py", "\nrng = np.random.default_rng(1)")
    means = uniform_arms(5)
    with pytest.warns(RuntimeWarning):
        chosen, _ = g["play"](means, g["ucb1"], 10, np.random.default_rng(5))
    assert (chosen == np.arange(10)).all()


def test_auer_bound_holds_on_the_instance_of_the_chapter():
    g = load("s12_auer_bound.py", "\nrng = np.random.default_rng(1)")
    arms = np.linspace(0.05, 0.95, 10)
    means = np.tile(arms, (100, 1))
    chosen, _ = g["play"](means, g["ucb1"], 2000, np.random.default_rng(6))
    assert g["regret"](means, chosen)[:, -1].mean() < g["auer_bound"](arms, 2000)


def test_thompson_beats_epsilon_on_the_easy_instance_over_many_runs():
    means = np.tile([0.9] + [0.1] * 9, (500, 1))
    assert final(means, f["thompson"])[0] < 0.5 * final(means, f["epsilon_greedy"](0.1))[0]


def test_thompson_sends_pulls_in_proportion_to_the_chance_of_being_best():
    estimates = np.tile([0.7, 0.5], (200_000, 1))
    counts = np.tile([10.0, 4.0], (200_000, 1))
    a = f["thompson"](estimates, counts, 0, np.random.default_rng(7))
    assert abs((a == 0).mean() - 0.7582) < 0.005


def test_thompson_crashes_on_real_valued_rewards():
    g = load("s14_real_rewards.py", "\nrng = np.random.default_rng(1)")
    with pytest.raises(ValueError, match="<= 0"):
        g["play"](uniform_arms(200), g["thompson"], 50, np.random.default_rng(1))


def test_constant_step_beats_averages_when_arms_wander():
    g = load("s18_drifting.py", "\nMETHODS = {")
    start = uniform_arms(300)
    averages = g["play"](start, g["epsilon_greedy"](0.1), 1500, np.random.default_rng(8), change=g["wander"])
    constant = g["play"](start, g["epsilon_greedy"](0.1), 1500, np.random.default_rng(8), step=0.1, change=g["wander"])
    assert constant[:, -300:].mean() < 0.7 * averages[:, -300:].mean()


def test_context_means_stay_within_range():
    source = (STEPS / "s19_contextual.py").read_text(encoding="utf8").split("\nprint(")[0]
    names = {}
    exec(source, names)
    x = names["unit"](np.random.default_rng(0).normal(size=(names["RUNS"], names["DIM"])))
    means = names["means_of"](x)
    assert means.min() >= 0.1 - 1e-9 and means.max() <= 0.9 + 1e-9
