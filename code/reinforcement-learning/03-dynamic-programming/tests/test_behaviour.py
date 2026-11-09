"""What the chapter's code must do, and mutants that the checks must catch."""
from pathlib import Path

import numpy as np
import pytest

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step="s06_value_iteration.py", stop="\nP, r = arrays()"):
    names = {}
    exec((STEPS / step).read_text(encoding="utf8").split(stop)[0], names)
    return names


f = load()
place = load("s03_in_place.py")
capped = load("s12_capped.py", "\nP, r = arrays(slip=0.0)")
unmasked = load("s13_unmasked.py")
mean = load("s14_mean.py")
ties = load("s15_ties.py", "\nP, r = arrays(slip=0.0)")
contract = load("s08_contraction.py")
UNIFORM = np.full((25, 4), 0.25)


def random_problem(rng, states=6, actions=3):
    return rng.dirichlet(np.ones(states), size=(states, actions)), rng.uniform(0, 1, size=(states, actions))


def test_one_backup_by_hand():
    P, r = f["arrays"]()
    v = f["backup"](P, r, np.zeros(25), UNIFORM, 0.9)
    assert v[15] == pytest.approx(1.25) and v[20] == 0.0 and v[10] == 0.0


def test_sweeps_match_the_solve():
    P, r = f["arrays"]()
    v, _ = f["evaluate"](P, r, UNIFORM, 0.9)
    exact = np.linalg.solve(np.eye(25) - 0.9 * P.mean(axis=1), r.mean(axis=1))
    assert np.abs(v - exact).max() < 1e-6


@pytest.mark.parametrize("gamma", [0.9, 0.99])
def test_in_place_gives_the_same_values_in_fewer_sweeps(gamma):
    P, r = f["arrays"]()
    v1, n1 = f["evaluate"](P, r, UNIFORM, gamma)
    v2, n2 = place["evaluate_in_place"](P, r, UNIFORM, gamma)
    assert np.abs(v1 - v2).max() < 1e-6 and n2 < n1


def test_improvement_never_loses_over_random_problems():
    rng = np.random.default_rng(1)
    for _ in range(100):
        P, r = random_problem(rng)
        pi = rng.dirichlet(np.ones(3), size=6)
        v, _ = f["evaluate"](P, r, pi, 0.9)
        new = np.eye(3)[(r + 0.9 * P @ v).argmax(axis=1)]
        assert (f["evaluate"](P, r, new, 0.9)[0] - v).min() > -1e-6


def test_a_worsening_mutant_fails_the_same_check():
    P, r = random_problem(np.random.default_rng(1))
    pi = np.full((6, 3), 1 / 3)
    v, _ = f["evaluate"](P, r, pi, 0.9)
    worse = np.eye(3)[(r + 0.9 * P @ v).argmin(axis=1)]  # mutant: argmin
    assert (f["evaluate"](P, r, worse, 0.9)[0] - v).min() < -0.1


@pytest.mark.parametrize("seed", range(5))
def test_policy_and_value_iteration_agree_with_brute_force(seed):
    rng = np.random.default_rng(seed)
    P, r = random_problem(rng, states=4, actions=2)
    P = np.pad(P, ((0, 0), (0, 2), (0, 0)))[:, :2, :]
    r = r[:, :2]
    best = np.max([np.linalg.solve(np.eye(4) - 0.9 * P[np.arange(4), list(p)], r[np.arange(4), list(p)])
                   for p in np.ndindex(2, 2, 2, 2)], axis=0)
    assert f["value_iteration"](P, r, 0.9)[0] == pytest.approx(best, abs=1e-6)
    e = np.eye(2)[np.zeros(4, dtype=int)]
    v, _ = np.zeros(4), 0
    while True:
        v = np.linalg.solve(np.eye(4) - 0.9 * (e[:, :, None] * P).sum(axis=1), (e * r).sum(axis=1))
        new = np.eye(2)[(r + 0.9 * P @ v).argmax(axis=1)]
        if (new == e).all():
            break
        e = new
    assert v == pytest.approx(best, abs=1e-6)


def test_values_never_exceed_the_prize_and_the_unmasked_mutant_does():
    P, r = f["arrays"]()
    assert f["value_iteration"](P, r, 0.99)[0].max() <= 7.0
    Pu, ru = unmasked["arrays"]()
    assert unmasked["value_iteration"](Pu, ru, 0.99)[0].max() > 7.0
    assert unmasked["greedy"](Pu, ru, unmasked["value_iteration"](Pu, ru, 0.99)[0], 0.99)[20].argmax() == f["UP"]
    assert f["greedy"](P, r, f["value_iteration"](P, r, 0.99)[0], 0.99)[20].argmax() == f["RIGHT"]


def test_the_mean_mutant_is_only_an_evaluation():
    P, r = f["arrays"]()
    v, _ = mean["value_iteration"](P, r, 0.9)
    assert v == pytest.approx(f["evaluate"](P, r, UNIFORM, 0.9)[0], abs=1e-6)
    assert f["value_iteration"](P, r, 0.9)[0][20] > v[20] + 2


def test_a_circling_policy_hits_the_cap_with_a_cost_and_finishes_without_one():
    P, r = f["arrays"](slip=0.0)
    circle = np.eye(4)[np.full(25, f["UP"])]
    circle[[20, 21, 16, 15]] = np.eye(4)[[f["RIGHT"], f["UP"], f["LEFT"], f["DOWN"]]]
    assert f["evaluate"](P, r, circle, 1.0)[0][20] == 0.0
    costed = r.copy()
    costed[[s for s in range(25) if s not in f["PRIZES"]]] -= 0.01
    assert capped["evaluate"](P, costed, circle, 0.99)[0][20] == pytest.approx(-1.0, abs=1e-5)
    with pytest.raises(RuntimeError, match="no convergence"):
        capped["evaluate"](P, costed, circle, 1.0, cap=1000)


def test_random_ties_never_settle_though_the_values_are_optimal():
    P, r = ties["arrays"](slip=0.0)
    rng = np.random.default_rng(0)
    pi = np.eye(4)[np.zeros(25, dtype=int)]
    for _ in range(30):
        new = ties["greedy"](P, r, ties["evaluate"](P, r, pi, 0.9)[0], 0.9, rng)
        changed = (new != pi).any()
        pi = new
    assert changed
    assert ties["evaluate"](P, r, pi, 0.9)[0] == pytest.approx(f["value_iteration"](P, r, 0.9)[0], abs=1e-6)


def test_the_ratio_is_gamma_only_without_an_ending():
    P, r = f["arrays"]()
    again = P.copy()
    for s in f["PRIZES"]:
        again[s, :, f["START"]] = 1.0
    going = contract["changes"](again, r, 0.9)
    assert going[-1] / going[-2] == pytest.approx(0.9, abs=1e-3)
    ending = contract["changes"](P, r, 0.99)
    assert ending[-1] / ending[-2] < 0.8 and len(ending) < 40


def test_the_loss_bound_holds_on_random_problems():
    rng = np.random.default_rng(2)
    for _ in range(50):
        P, r = random_problem(rng)
        star, _ = f["value_iteration"](P, r, 0.9, tol=1e-10)
        v = star + rng.uniform(-0.5, 0.5, size=6)
        pi = np.eye(3)[(r + 0.9 * P @ v).argmax(axis=1)]
        loss = (star - f["evaluate"](P, r, pi, 0.9)[0]).max()
        assert loss <= 2 * 0.9 * np.abs(v - star).max() / 0.1 + 1e-6
