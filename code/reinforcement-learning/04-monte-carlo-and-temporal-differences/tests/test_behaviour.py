"""What the chapter's code must do, and mutants that the checks must catch."""
from pathlib import Path

import numpy as np
import pytest

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step="s05_td.py", stop="\ntruth = exact()"):
    names = {}
    exec((STEPS / step).read_text(encoding="utf8").split(stop)[0], names)
    return names


f = load()
every = load("s03_first_visit.py")
mutant = load("s13_terminal.py")
long_walk = load("s12_traces.py", "\nrng = np.random.default_rng(0)")
n_step = load("s10_n_step.py", "\nALPHAS = ")


def episodes(seed, n, module=f):
    rng = np.random.default_rng(seed)
    return [module["walk"](rng) for _ in range(n)]


def test_exact_values_are_the_exit_probabilities():
    assert f["exact"]() == pytest.approx(np.arange(1, 6) / 6)


def test_an_episode_is_connected_and_pays_only_on_the_right():
    for seed in range(20):
        steps = f["walk"](np.random.default_rng(seed))
        assert steps[0][0] == 2 and steps[-1][2] is None
        assert all(a[2] == b[0] for a, b in zip(steps, steps[1:], strict=False))
        assert steps[-1][1] == float(steps[-1][0] == 4)
        assert sum(x[1] for x in steps[:-1]) == 0.0


def test_monte_carlo_estimates_converge_across_seeds():
    truth = f["exact"]()
    for seed in range(3):
        data = episodes(seed, 2000)
        assert f["rms"](every["every_visit"](data), truth) < 0.05
        assert f["rms"](every["first_visit"](data), truth) < 0.05


def test_first_visit_uses_one_return_per_episode():
    data = [[(2, 0.0, 1), (1, 0.0, 2), (2, 1.0, None)]]
    assert every["first_visit"](data)[2] == 1.0 and every["every_visit"](data)[2] == 1.0


def test_td_one_episode_by_hand():
    v = f["td0"]([[(2, 0.0, 3), (3, 0.0, 4), (4, 1.0, None)]], 0.1)
    assert v == pytest.approx([0.5, 0.5, 0.5, 0.5, 0.55])
    m = f["constant_mc"]([[(2, 0.0, 3), (3, 0.0, 4), (4, 1.0, None)]], 0.1)
    assert m == pytest.approx([0.5, 0.5, 0.55, 0.55, 0.55])


def test_td_beats_monte_carlo_at_a_small_step_over_seeds():
    truth = f["exact"]()
    td, mc = [], []
    for seed in range(30):
        data = episodes(seed, 100)
        td.append(f["rms"](f["td0"](data, 0.05), truth))
        mc.append(f["rms"](f["constant_mc"](data, 0.02), truth))
    assert np.mean(td) < np.mean(mc)


def test_the_terminal_mutant_leaves_the_range_and_the_real_one_does_not():
    data = episodes(4, 1000)
    assert mutant["td0"](data, 0.05).max() > 2.0
    assert f["td0"](data, 0.05).max() <= 1.0


def test_step_one_freezes_at_a_step_function():
    truth = f["exact"]()
    for seed in range(5):
        v = f["td0"](episodes(seed, 300), 1.0)
        assert v[0] == 0.0 and v[1] == 0.0 and v[3] == 1.0 and v[4] == 1.0 and v[2] in (0.0, 1.0)
        assert f["rms"](v, truth) == pytest.approx(0.325, abs=0.001)


def test_batch_answers_differ_as_printed():
    b = load("s09_batch.py", '\nprint("batch Monte Carlo')
    assert b["batch"](b["mc_update"]) == pytest.approx([0.0, 0.75], abs=1e-6)
    assert b["batch"](b["td_update"]) == pytest.approx([0.75, 0.75], abs=1e-6)


def test_n_step_one_is_td_and_a_long_n_is_monte_carlo():
    data = [([9, 10, None], [0.0, 1.0])]
    one = n_step["n_step"](data, 1, 0.5)
    assert one[10] == 0.5 and one[9] == 0.0
    long = n_step["n_step"](data, 8, 0.5)
    assert long[9] == 0.5 and long[10] == 0.5


@pytest.mark.parametrize("lam", [0.0, 0.5, 0.9, 1.0])
def test_forward_and_backward_match_across_seeds(lam):
    for seed in range(3):
        data = episodes(seed, 5, long_walk)
        f_v, b_v = long_walk["forward"](data, lam, 0.03), long_walk["backward"](data, lam, 0.03)
        assert np.abs(f_v - b_v).max() < 1e-10


def test_a_wrong_trace_decay_breaks_the_match():
    data = episodes(1, 5, long_walk)
    assert np.abs(long_walk["forward"](data, 0.9, 0.03) - long_walk["backward"](data, 0.5, 0.03)).max() > 1e-3


def test_lambda_zero_and_one_are_the_two_ends():
    data = episodes(2, 1, long_walk)
    states, rewards = data[0]
    v = long_walk["forward"](data, 1.0, 0.1)
    expected = np.zeros(19)
    for s in states[:-1]:
        expected[s] += 0.1 * sum(rewards)
    assert v == pytest.approx(expected)
