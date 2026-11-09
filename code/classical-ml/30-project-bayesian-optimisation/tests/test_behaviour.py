"""What the chapter claims, run from its steps on cheap functions where it can, with mutants the checks must catch."""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
STEPS = HERE / "steps"
sys.path.insert(0, str(STEPS))


def load(step):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


def loop(f, seed, acquisition, tries=40):
    """The loop of s05 on a cheap function f: same start, same candidates, same surrogate."""
    s05, s09 = load("s05_loop"), load("s09_noise_floor")
    rng = np.random.default_rng(seed)
    U = rng.random((8, 4))
    v = f(U)
    while len(v) < tries:
        u = s05.propose(s09.Surrogate(U, v), U, v, rng, acquisition)
        U, v = np.vstack([U, u]), np.append(v, f(u))
    return np.maximum.accumulate(v)


def bowl(U):
    return -((np.atleast_2d(U) - 0.3) ** 2).sum(1)


def test_acceptance_passes_and_reversed_ei_fails():
    s04, s06 = load("s04_ei"), load("s06_compare")
    rs = np.array([np.maximum.accumulate(bowl(np.random.default_rng(s).random((40, 4)))) for s in range(10)])
    good = np.array([loop(bowl, s, s04.expected_improvement) for s in range(10)])
    bad = np.array([loop(bowl, s, lambda m, sd, b: -s04.expected_improvement(m, sd, b)) for s in range(10)])
    assert s06.accept(rs, good)
    assert not s06.accept(rs, bad)


def test_ei_closed_form_matches_monte_carlo():
    ei = load("s04_ei").expected_improvement
    rng = np.random.default_rng(1)
    for mean, sd in ((0.0, 1.0), (-1.0, 0.5), (0.3, 0.1)):
        draws = np.maximum(rng.normal(mean, sd, 400_000), 0)
        assert abs(ei(mean, sd, 0.0) - draws.mean()) < 4 * draws.std() / np.sqrt(len(draws))


def test_settings_ends_and_scales():
    s01 = load("s01_objective")
    lo, hi = s01.settings([0, 0, 0, 0]), s01.settings([1, 1, 1, 1])
    assert lo == {"learning_rate": 1e-3, "max_depth": 1, "min_child_weight": 0.1, "reg_lambda": 1e-2}
    assert hi["max_depth"] == 10 and np.isclose(hi["learning_rate"], 1) and np.isclose(hi["min_child_weight"], 10**2.5)
    assert np.isclose(s01.settings([0.5] * 4)["learning_rate"], 10**-1.5)
    assert np.isclose(s01.settings([0.5] * 4, log=False)["learning_rate"], 0.5005)
    assert s01.settings([0.5] * 20) == s01.settings([0.5] * 4)


def test_cliff_at_half_the_hessian():
    s01 = load("s01_objective")
    base = {"learning_rate": 0.3, "max_depth": 3, "reg_lambda": 1.0}
    assert s01.cv_auc({**base, "min_child_weight": 155.0}) == 0.5
    assert s01.cv_auc({**base, "min_child_weight": 150.0}) > 0.6
    ys = s01.Y[s01.SEARCH]
    halves = [len(a) * ys[a].mean() * (1 - ys[a].mean()) / 2 for a, _ in s01.FOLDS]
    assert 150 < min(halves) and max(halves) < 155


def test_repeats_crash_the_surrogate_and_the_floor_fixes_it():
    s03, s09 = load("s03_surrogate"), load("s09_noise_floor")
    U = np.random.default_rng(0).random((10, 4))
    U, v = np.vstack([U, U[:2]]), np.r_[bowl(U), bowl(U[:2])]
    with pytest.raises(np.linalg.LinAlgError):
        s03.Surrogate(U, v)
    gp = s09.Surrogate(U, v)
    m, s = gp.predict(U[:3])
    assert np.allclose(m, v[:3], atol=0.05) and np.all(s < 0.2)


def test_surrogate_mutant_without_standardising_is_worse():
    s09 = load("s09_noise_floor")
    rng = np.random.default_rng(2)
    U, C = rng.random((30, 4)), rng.random((300, 4))
    f = lambda P: 0.9 + 0.01 * bowl(P)  # noqa: E731
    m, _ = s09.Surrogate(U, f(U)).predict(C)
    source = (STEPS / "s09_noise_floor.py").read_text(encoding="utf8").split("\n\nif __name__")[0]
    old = "self.U, self.mu, self.sd = U, v.mean(), v.std()"
    assert source.count(old) == 1
    space = {"__name__": "mutant", "__file__": str(STEPS / "s09_noise_floor.py")}
    exec(compile(source.replace(old, "self.U, self.mu, self.sd = U, 0.0, 1.0"), "mutant", "exec"), space)
    bad, _ = space["Surrogate"](U, f(U)).predict(C)
    assert np.abs(m - f(C)).mean() < np.abs(bad - f(C)).mean() / 5
