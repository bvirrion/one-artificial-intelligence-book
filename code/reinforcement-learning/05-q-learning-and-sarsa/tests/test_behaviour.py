"""Behaviour of the chapter's learners, and mutants that each test must catch."""
import random
from pathlib import Path

import numpy as np
import pytest

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step, stop):
    names = {}
    exec((STEPS / step).read_text(encoding="utf8").split(stop)[0], names)
    return names


CLIFF = load("s01_cliff.py", "\n\nbest = optimal()")
RUNS = load("s06_hundred_runs.py", '\n\nprint("method')
FALLS = load("s15_fall_ends.py", '\n\nprint("cost')
ZERO = load("s13_zero_table.py", "\n\nrng = random.Random(0)")
COND = load("s09_conditions.py", "\n\nSCHEDULES =")
RANDOM = load("s12_random_behaviour.py", "\n\nbest = optimal()")
EXPECTED = load("s08_expected_sarsa.py", '\n\nprint("mean return')


def test_step_rules():
    step = CLIFF["step"]
    assert step(36, 1) == (36, -100.0, False)
    assert step(36, 0) == (24, -1.0, False)
    assert step(35, 2) == (47, -1.0, True)
    assert step(0, 0) == (0, -1.0, False)


def test_optimal_values():
    q = CLIFF["optimal"]()
    assert max(q[36]) == -13.0
    assert q[36][1] == -113.0
    assert len(CLIFF["path_of"](q)) - 1 == 13


@pytest.mark.parametrize("seed", range(5))
def test_q_learning_finds_the_edge_and_sarsa_does_not(seed):
    q, _ = RUNS["q_learning"](random.Random(seed))
    assert RUNS["greedy_return"](q) == -13.0
    q, _ = RUNS["sarsa"](random.Random(seed))
    assert RUNS["greedy_return"](q) < -13.0


def test_ranking_flips_over_seeds():
    online = {"sarsa": [], "q_learning": []}
    for seed in range(10):
        for name in online:
            online[name].append(sum(RUNS[name](random.Random(seed))[1][-100:]) / 100)
    assert np.median(online["sarsa"]) > np.median(online["q_learning"])


def mutant_sarsa_target_max(rng):
    """A mutant: SARSA with Q-learning's target. Its greedy path must then be the edge."""
    g = load("s03_sarsa.py", "\n\nq, returns = sarsa(random.Random(0))")
    src = (STEPS / "s03_sarsa.py").read_text(encoding="utf8").split("\n\nq, returns = sarsa(random.Random(0))")[0]
    names = {}
    exec(src.replace("r + q[to][b]", "r + max(q[to])"), names)
    return names["sarsa"](rng)[0], g


def test_mutant_of_sarsa_is_caught():
    q, _ = mutant_sarsa_target_max(random.Random(0))
    assert RUNS["greedy_return"](q) == -13.0  # the real SARSA is below -13 on this seed
    assert RUNS["greedy_return"](RUNS["sarsa"](random.Random(0))[0]) < -13.0


def test_fall_ending_the_episode():
    g = dict(FALLS)
    src = (STEPS / "s15_fall_ends.py").read_text(encoding="utf8").split('\n\nprint("cost')[0]
    exec(src, g)
    for cost, ends, value in ((100.0, False, -113.0), (100.0, True, -100.0), (10.0, True, -10.0)):
        g["FALL"], g["FALL_ENDS"] = cost, ends
        q, _ = g["q_learning"](random.Random(0))
        assert q[36][1] == pytest.approx(value, abs=0.5)


def test_zero_table_stalls_only_with_first_action_ties():
    run = ZERO["run"]
    first = ZERO["first_best"]
    rng = random.Random(0)
    assert "still running" in run(lambda q, s, rng: first(q, s), rng, limit=500)
    assert "episodes done" in run(lambda q, s, rng: ZERO["act"](q, s, 0.0, rng), rng)


@pytest.mark.parametrize("seed", range(5))
def test_expected_sarsa_at_zero_matches_q_learning(seed):
    a = EXPECTED["expected_sarsa"](random.Random(seed), 60, 0.5, 0.0)[0]
    b = EXPECTED["q_learning"](random.Random(seed), 60, 0.5, 0.0)[0]
    assert a == b


def test_step_schedules_order():
    COND["CHECKS"] = (300,)
    done = {}
    for name, schedule in (("constant", lambda n: 0.1), ("poly", lambda n: n**-0.7), ("square", lambda n: 1 / n**2)):
        done[name] = np.median(COND["run"](schedule, 300, runs=5)[300])
    assert done["poly"] < done["constant"] < done["square"]


def test_random_behaviour_q_learning_finds_best_over_seeds():
    g = RANDOM
    for seed in range(3):
        q = g["learn_from_random"](random.Random(seed), "q-learning", moves=20000)
        assert g["greedy_return"](q) == -7.0
    q = g["learn_from_random"](random.Random(0), "sarsa", moves=20000)
    assert max(q[g["START"]]) < -100.0
