"""What the chapter claims, run from its steps, with mutants the checks must catch."""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))


def load(step):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


R = load("s01_rentals")
S = load("s03_scores")
M = load("s06_more")
H = load("s10_corrupt")


def test_table_is_seeded_and_has_the_planted_shape():
    a, b = R.make_rentals(), R.make_rentals()
    assert np.array_equal(a["count"], b["count"])
    assert len(a["count"]) == 730
    assert a["year"].sum() == 365


def test_r2_of_the_mean_is_zero_and_of_truth_is_one():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    X = np.ones((4, 1))
    assert abs(S.scores(X, y, np.array([y.mean()]))[1]) < 1e-12
    assert S.scores(y[:, None], y, np.array([1.0]))[1] == 1.0


def test_design_recovers_planted_effects_and_a_mutant_design_does_not():
    table = R.make_rentals()
    X, y = M.design(table), table["count"]
    w = S.fit(X, y)
    assert abs(w[M.NAMES.index("year")] - 1800) < 150
    assert abs(w[M.NAMES.index("rainy")] + 1900) < 250
    shuffled = X.copy()
    shuffled[:, 3] = np.random.default_rng(0).permutation(shuffled[:, 3])  # mutant: the year column is scrambled
    assert abs(S.fit(shuffled, y)[3] - 1800) > 1000


def test_huber_at_a_huge_delta_is_least_squares_and_a_small_delta_differs():
    table = R.make_rentals()
    temp, count = table["temp"], table["count"]
    X = np.column_stack([np.ones_like(temp), temp])
    assert np.abs(H.huber_fit(X, count, 1e9) - S.fit(X, count)).max() < 1e-6
    assert np.abs(H.huber_fit(X, count, 100.0) - S.fit(X, count)).max() > 10


def test_huber_gradient_vanishes_at_the_fixed_point():
    table = R.make_rentals()
    temp, count = table["temp"], table["count"]
    X = np.column_stack([np.ones_like(temp), temp])
    w = H.huber_fit(X, count, 1000.0, steps=200)
    r = count - X @ w
    psi = np.clip(r, -1000.0, 1000.0)
    assert np.abs(X.T @ psi).max() < 1e-3
    # Mutant: the plain residual in place of the clipped one is not zero there.
    assert np.abs(X.T @ r).max() > 100


def test_likelihood_gap_ignores_constants():
    L = load("s08_likelihood")
    a, b = np.array([1.0, -1.0]), np.array([2.0, 0.0])
    gap = L.negative_log_likelihood(b, 3.0) - L.negative_log_likelihood(a, 3.0)
    assert abs(gap - (4.0 - 2.0) / (2 * 9.0)) < 1e-12


def test_coverage_rises_with_z():
    C = load("s09_coverage")
    assert C.coverage(0.674) < C.coverage(1.282) < C.coverage(2.5)
