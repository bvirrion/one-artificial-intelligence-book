"""What the chapter claims, run from its steps, with mutants the checks must catch."""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
STEPS = HERE / "steps"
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
    space = {"__name__": "mutant", "__file__": str(STEPS / f"{step}.py")}
    exec(compile(source.replace(old, new), "mutant", "exec"), space)
    return space


def consistent(learn, sample, theta=0.3, runs=200):
    rng = np.random.default_rng(1)
    for _ in range(runs):
        x, y = sample(30, rng)
        t = learn(x, y)
        if t < theta or np.any((x >= t) != y.astype(bool)):
            return False
    return True


def test_threshold_learner_is_consistent_and_never_below_target():
    s = load("s01_threshold")
    assert consistent(s.learn, s.sample)
    m = mutant("s01_threshold", "x[y == 1].min()", "x[y == 1].mean()")
    assert not consistent(m["learn"], m["sample"])


def failure_rate(module, m=20, runs=20000):
    rng = np.random.default_rng(2)
    return np.mean([module["error"](module["learn"](*module["sample"](m, rng))) > 0.1 for _ in range(runs)])


def test_failure_rate_is_exactly_one_minus_eps_to_the_m():
    s = vars(load("s02_failure_rate"))
    assert abs(failure_rate(s) - 0.9**20) < 4 * np.sqrt(0.12 * 0.88 / 20000)
    m = mutant("s02_failure_rate", "return theta_hat - THETA", "return theta_hat")
    assert failure_rate(m) > 0.5


def test_worst_consistent_rule_error_has_mean_point_nine_to_the_m():
    s = load("s03_finite")
    assert abs(s.worst_error(20, 20000, np.random.default_rng(3)).mean() - 0.9**20) < 0.005
    m = mutant("s03_finite", "0.1 * (~seen).sum(1)", "0.1 * seen.sum(1)")
    assert abs(m["worst_error"](20, 20000, np.random.default_rng(3)).mean() - 0.9**20) > 0.1


def test_noisy_threshold_true_errors_match_simulation():
    s = load("s05_uniform")
    rng = np.random.default_rng(4)
    x = rng.random(400000)
    y = (x >= 0.3) ^ (rng.random(400000) < 0.2)
    for i in (0, 300, 700):
        assert abs(np.mean((x >= s.GRID[i]) != y) - s.true_errors()[i]) < 0.003
    m = mutant("s05_uniform", "(1 - 2 * FLIP)", "(1 - FLIP)")
    assert abs(np.mean((x >= m["GRID"][700]) != y) - m["true_errors"]()[700]) > 0.05


def test_shattering_tests():
    s = load("s07_shatter")
    diamond = np.array([[0, 1], [1, 0], [0, -1], [-1, 0.0]])
    square = np.array([[0, 0], [1, 0], [0, 1], [1, 1.0]])
    assert s.shattered(diamond, s.rectangle_can) and not s.shattered(square, s.rectangle_can)
    assert s.shattered(np.array([[0, 0], [1, 0], [0, 1.0]]), s.halfplane_can)
    assert not s.shattered(square, s.halfplane_can)
    assert s.shattered(np.array([1.0, 2.0]), s.interval_can) and not s.shattered(np.array([1.0, 2, 3]), s.interval_can)
    m = mutant("s07_shatter", "return not np.any(inside & (labels == 0))", "return True")
    assert m["shattered"](square, m["rectangle_can"])


def test_growth_function_against_sauer():
    s = load("s09_growth")
    assert [s.interval_labelings(m) for m in range(1, 9)] == [s.sauer(m, 2) for m in range(1, 9)]
    rng = np.random.default_rng(5)
    assert all(s.rectangle_labelings(rng.random((m, 2))) <= s.sauer(m, 4) for m in range(1, 9))
    assert s.rectangle_labelings(np.array([[0, 1], [1, 0], [0, -1], [-1, 0.0]])) == 16
    m = mutant("s09_growth", "cuts = np.arange(m + 1)", "cuts = np.arange(m)")
    assert m["interval_labelings"](5) != s.sauer(5, 2)


def test_vc_bound_constants():
    s = load("s10_vc_bound")
    assert round(float(s.vc_bound(1, 0.1, 0.05))) == 1267
    m = mutant("s10_vc_bound", "return 8 / eps", "return 4 / eps")
    assert round(float(m["vc_bound"](1, 0.1, 0.05))) != 1267


def test_elimination_keeps_target_and_error_formula():
    s = load("s11_conjunctions")
    rng = np.random.default_rng(6)
    X = (rng.random((30, s.N)) < s.P).astype(int)
    kept = s.learn(X, X[:, s.TARGET].all(1))
    assert set(s.TARGET) <= set(kept.tolist())
    Xn = rng.random((400000, s.N)) < s.P
    measured = np.mean(Xn[:, kept].all(1) != Xn[:, s.TARGET].all(1))
    assert abs(measured - s.true_error(kept)) < 0.003
    m = mutant("s11_conjunctions", "keep &= row.astype(bool)", "keep |= row.astype(bool)")
    assert len(m["learn"](X, X[:, s.TARGET].all(1))) == s.N


def test_remembering_rule_and_network_count():
    s = load("s12_after_looking")
    rng = np.random.default_rng(7)
    x, y = rng.random(50), rng.integers(0, 2, 50)
    assert np.all(s.remember(x, y)(x) == y)
    n = load("s13_network")
    assert n.parameters(n.LAYERS) == 11 * 128 + 128 + 128 * 128 + 128 + 128 * 2 + 2 == 18306
    m = mutant("s13_network", "a * b + b", "a * b")
    assert m["parameters"](n.LAYERS) != 18306
