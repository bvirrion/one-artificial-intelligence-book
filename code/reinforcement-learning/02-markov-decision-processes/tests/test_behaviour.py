"""What the chapter's code must do, and mutants that the checks must catch."""
from pathlib import Path

import numpy as np
import pytest

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step="s13_time_limit.py", stop="\nP, r = arrays(slip=0.1)"):
    names = {}
    exec((STEPS / step).read_text(encoding="utf8").split(stop)[0], names)
    return names


f = load()
key = load("s14_hidden_key.py", "\nP, r = arrays()")
many = load("s10_all_policies.py", "\nP, r = random_mdp(np.random.default_rng(0))")


def test_a_wall_keeps_the_robot_in_place_and_a_prize_ends_the_episode():
    env = f["Grid"]()
    assert env.reset(0) == 20
    assert env.step(f["LEFT"])[0] == 20
    env.s = 15
    s, reward, terminated, truncated, _ = env.step(f["UP"])
    assert (s, reward, terminated, truncated) == (10, 5.0, True, False)


def test_the_limit_truncates_and_never_terminates():
    env = f["Grid"](limit=3)
    env.reset(0)
    results = [env.step(f["LEFT"]) for _ in range(3)]
    assert [x[2] for x in results] == [False] * 3
    assert [x[3] for x in results] == [False, False, True]


def test_a_prize_reached_on_the_last_step_is_terminated_not_truncated():
    env = f["Grid"](limit=1)
    env.reset(0)
    env.s = 15
    _, _, terminated, truncated, _ = env.step(f["UP"])
    assert terminated and not truncated


def test_returns_by_hand():
    assert f["discounted_return"]([0.0, 0.0, 5.0], 0.9) == pytest.approx(4.05)
    assert f["discounted_return"]([1.0, 1.0], 0.5) == pytest.approx(1.5)


@pytest.mark.parametrize("gamma", [0.5, 0.9, 0.99])
def test_the_solve_matches_the_powers_of_gamma(gamma):
    P, r = f["arrays"](0.0)
    assert f["evaluate"](P, r, f["to_near"](), gamma)[20] == pytest.approx(5 * gamma)
    assert f["evaluate"](P, r, f["to_far"](), gamma)[20] == pytest.approx(7 * gamma**7)


def test_rows_sum_to_one_on_live_states_and_zero_on_prizes():
    P, r = f["arrays"](0.1)
    totals = P.sum(axis=2)
    for s in range(25):
        assert totals[s] == pytest.approx(np.zeros(4) if s in f["PRIZES"] else np.ones(4))
    assert P[20, f["UP"], 20] == pytest.approx(0.05) and P[20, f["UP"], 15] == pytest.approx(0.925)
    assert P[15, f["UP"], 15] == pytest.approx(0.025) and r[15, f["UP"]] == pytest.approx(4.625)


def test_the_model_passes_its_check_and_a_wrong_model_fails_it():
    P, r = f["arrays"](0.1)
    assert f["check_arrays"](P, r, 0.1, samples=300) < 5
    wrong, _ = f["arrays"](0.0)  # mutant: the model forgets the slip
    wrong = 0.8 * wrong + 0.2 * P
    assert f["check_arrays"](wrong, r, 0.1, samples=300) > 5


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_solve_and_rollouts_agree_over_seeds(seed):
    P, r = f["arrays"](0.1)
    v = f["evaluate"](P, r, f["to_far"](), 0.99)[20]
    mean, se = f["rollout_mean"](f["Grid"](0.1), f["to_far"](), 0.99, episodes=1500, seed=seed)
    assert abs(v - mean) < 4 * se


def test_an_off_by_one_power_is_caught_by_the_same_comparison():
    P, r = f["arrays"](0.1)
    v = f["evaluate"](P, r, f["to_far"](), 0.99)[20]
    env, policy = f["Grid"](0.1), f["to_far"]()
    env.reset(1)
    returns = []
    for _ in range(1500):  # mutant: gamma ** (t + 1)
        rewards = [x[2] for x in f["episode"](env, lambda s: policy[s])]
        returns.append(sum(0.99 ** (t + 1) * x for t, x in enumerate(rewards)))
    assert abs(v - np.mean(returns)) > 5 * np.std(returns) / 1500**0.5


def test_q_of_the_policy_action_is_v():
    P, r = f["arrays"](0.1)
    policy = f["to_far"]()
    v = f["evaluate"](P, r, policy, 0.99)
    q = f["q_from_v"](P, r, v, 0.99)
    assert q[np.arange(25), policy] == pytest.approx(v)


def test_gamma_one_is_fine_for_a_policy_that_ends_and_singular_for_one_that_circles():
    P, r = f["arrays"](0.0)
    assert f["evaluate"](P, r, f["to_far"](), 1.0)[20] == pytest.approx(7.0)
    circle = f["to_far"]()
    circle[[20, 21, 16, 15]] = [f["RIGHT"], f["UP"], f["LEFT"], f["DOWN"]]
    assert f["evaluate"](P, r, circle, 0.99)[20] == pytest.approx(0.0)
    with pytest.raises(np.linalg.LinAlgError):
        f["evaluate"](P, r, circle, 1.0)


def test_truncation_bias_falls_on_the_far_plan_and_bootstrapping_removes_it():
    P, r = f["arrays"](0.1)
    far = f["evaluate"](P, r, f["to_far"](), 0.99)
    final, boot = f["truncated_mean"](8, f["to_far"](), far, 0.99, episodes=1500)
    assert final < far[20] - 1.5
    assert boot == pytest.approx(far[20], abs=0.1)
    near = f["evaluate"](P, r, f["to_near"](), 0.99)
    final, _ = f["truncated_mean"](8, f["to_near"](), near, 0.99, episodes=1500)
    assert final == pytest.approx(near[20], abs=0.1)


def test_one_policy_is_best_everywhere_in_random_problems():
    for seed in range(100):
        P, r = many["random_mdp"](np.random.default_rng(seed))
        _, values = many["all_values"](P, r, 0.9)
        assert (values == values.max(axis=0)).all(axis=1).any()


def test_hidden_key_full_state_wins_and_no_memoryless_deterministic_policy_scores():
    P, r = key["arrays"]()
    n = len(key["states"])
    best_full = max(key["value"](P, r, [(c >> i) & 1 for i in range(n)]) for c in range(2**n))
    assert best_full == pytest.approx(0.9**5)
    blind = [key["value"](P, r, [(c >> cell) & 1 for cell, _ in key["states"]]) for c in range(2**5)]
    assert max(blind) == 0.0
    mixed = key["value"](P, r, [[1.0, 0.5, 0.4, 0.75, 0.0][cell] for cell, _ in key["states"]])
    assert 0.15 < mixed < best_full
