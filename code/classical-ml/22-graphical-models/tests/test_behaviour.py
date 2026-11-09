"""What the chapter claims, run from its steps, with mutants the checks must catch."""
import contextlib
import importlib.util
import io
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))


def load(step):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


def mutant(step, old, new):
    source = (STEPS / f"{step}.py").read_text(encoding="utf8").split("\n\nif __name__")[0]
    assert source.count(old) == 1, old
    space = {"__name__": "mutant"}
    exec(compile(source.replace(old, new), "mutant", "exec"), space)
    return space


NET = load("s04_sampling")
ELIM = load("s05_elimination")
HMM = load("s10_viterbi")
BW = load("s12_baum_welch")


def test_joint_sums_to_one_and_explaining_away():
    assert abs(sum(NET.TABLE.values()) - 1) < 1e-12
    assert NET.prob({"sprinkler": 1}, {"rain": 1}) == pytest.approx(NET.prob({"sprinkler": 1}, {}))
    assert NET.prob({"rain": 1}, {"wet": 1, "sprinkler": 1}) < NET.prob({"rain": 1}, {"wet": 1})
    broken = mutant("s01_sprinkler", "bern(P_WET[r, s], w)", "bern(P_WET[r, 0], w)")  # the sprinkler arrow dropped
    assert abs(sum(broken["TABLE"].values()) - 1) < 1e-12  # still a distribution, so the sum alone cannot catch it
    rain_given_wet = sum(p for v, p in broken["TABLE"].items() if v[0] and v[2]) / sum(
        p for v, p in broken["TABLE"].items() if v[2])
    assert abs(rain_given_wet - NET.prob({"rain": 1}, {"wet": 1})) > 0.1


def test_rejection_sampling_agrees_with_enumeration_on_common_evidence():
    estimate, kept = NET.rejection({"rain": 1}, {"wet": 1}, 20_000, seed=3)
    assert abs(estimate - NET.prob({"rain": 1}, {"wet": 1})) < 0.02 and kept > 5000


def test_elimination_matches_enumeration_and_a_transposed_table_does_not():
    for n in (3, 6, 10):
        assert ELIM.by_elimination(n)[0] == pytest.approx(ELIM.by_enumeration(n)[0], abs=1e-12)
    bad = mutant("s05_elimination", "message = message @ T[i]", "message = message @ T[i].T")
    assert abs(bad["by_elimination"](10)[0] - ELIM.by_enumeration(10)[0]) > 1e-3


def test_forward_matches_enumeration_and_scaling_matches_raw():
    x, _ = HMM.sample(10, seed=5)
    assert HMM.forward(x)[-1].sum() == pytest.approx(HMM.by_enumeration(x), rel=1e-12)
    x, _ = HMM.sample(200, seed=5)
    alpha, c = HMM.forward_scaled(x)
    assert np.log(c).sum() == pytest.approx(np.log(HMM.forward(x)[-1].sum()), abs=1e-9)
    bad = mutant("s07_forward", "alpha[t] = (alpha[t - 1] @ A) * B[:, x[t]]", "alpha[t] = (alpha[t - 1] @ A.T) * B[:, x[t]]")
    x, _ = HMM.sample(10, seed=5)
    assert abs(bad["forward"](x)[-1].sum() - HMM.by_enumeration(x)) > 1e-3 * HMM.by_enumeration(x)


def test_posteriors_match_brute_force_on_a_short_sequence():
    x, _ = HMM.sample(8, seed=2)
    gamma = HMM.posterior(x)[0]
    brute = np.zeros((8, 2))
    for z in itertools.product((0, 1), repeat=8):
        p = HMM.START[z[0]] * HMM.B[z[0], x[0]] * np.prod([HMM.A[z[t - 1], z[t]] * HMM.B[z[t], x[t]] for t in range(1, 8)])
        brute[np.arange(8), z] += p
    assert np.allclose(gamma, brute / brute.sum(1, keepdims=True))


def test_viterbi_is_the_best_path_by_brute_force():
    x, _ = HMM.sample(10, seed=4)
    path, score = HMM.viterbi(x)

    def logp(z):
        return np.log(HMM.START[z[0]] * HMM.B[z[0], x[0]]) + sum(
            np.log(HMM.A[z[t - 1], z[t]] * HMM.B[z[t], x[t]]) for t in range(1, len(x)))

    best = max(itertools.product((0, 1), repeat=10), key=logp)
    assert tuple(path) == best and score == pytest.approx(logp(best))


def stochastic(A, B):
    return np.allclose(A.sum(1), 1) and np.allclose(B.sum(1), 1)


@pytest.mark.parametrize("old,new", [
    ("xi / xi.sum(1, keepdims=True)", "xi / xi.sum(0, keepdims=True)"),
    ("B / B.sum(1, keepdims=True)", "B / B.sum(0, keepdims=True)"),
])
def test_baum_welch_never_falls_and_broken_m_steps_are_caught(old, new):
    x, _ = HMM.sample(800, seed=7)
    guess = (np.array([0.5, 0.5]), np.array([[0.8, 0.2], [0.2, 0.8]]), np.array([[1 / 6] * 6, [0.15] * 5 + [0.25]]))
    (start, A, B), history = BW.baum_welch(x, *guess, iters=60)
    assert all(b >= a - 1e-9 for a, b in zip(history, history[1:], strict=False)) and stochastic(A, B)
    (_, A_bad, B_bad), _ = mutant("s12_baum_welch", old, new)["baum_welch"](x, *guess, iters=60)
    assert not stochastic(A_bad, B_bad)  # a rising likelihood alone does not catch these
