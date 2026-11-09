"""What the chapter claims, run from its steps, with mutants the checks must catch."""
import contextlib
import importlib.util
import io
import sys
import warnings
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


B = load("s01_blobs")
L = load("s02_loss")
G = load("s03_gradient")
D = load("s04_descent")
S = load("s06_scale")
M = load("s08_softmax")


def numeric(w, b, X, y, h=1e-6):
    return np.array([(L.log_loss(w + h * e, b, X, y) - L.log_loss(w - h * e, b, X, y)) / (2 * h) for e in np.eye(2)])


def test_gradient_matches_finite_differences_and_a_mutant_does_not():
    X, y = B.blobs()
    w, b = np.array([0.5, -0.3]), 0.1
    assert np.abs(G.gradient(w, b, X, y)[0] - numeric(w, b, X, y)).max() < 1e-7
    error = y - B.sigmoid(X @ w + b)  # mutant: the sign is flipped
    assert np.abs(X.T @ error / len(y) - numeric(w, b, X, y)).max() > 0.5


def test_loss_at_zero_is_ln_2():
    X, y = B.blobs()
    assert abs(L.log_loss(np.zeros(2), 0.0, X, y) - np.log(2)) < 1e-12


def test_descent_lowers_the_loss_and_separates():
    X, y = B.blobs()
    w, b = D.descend(X, y)
    assert L.log_loss(w, b, X, y) < 0.1
    assert np.mean((X @ w + b > 0) == y) > 0.95


def test_scaling_uses_training_statistics_only():
    train, test = np.array([[1.0], [3.0]]), np.array([[100.0]])
    a, b = S.standardise(train, test)
    assert abs(a.mean()) < 1e-12
    assert b[0, 0] == (100.0 - 2.0) / 1.0
    assert abs((test - test.mean()) / 1.0)[0, 0] == 0  # the mutant with the test's own mean gives zero


def test_raw_table_overflows_at_the_scaled_rate_and_scaled_does_not():
    X_raw, y, X_new_raw, _ = S.table()
    X, _ = S.standardise(X_raw, X_new_raw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w, b = D.descend(X_raw, y, rate=0.5, steps=3)
        assert not np.isfinite(L.log_loss(w, b, X_raw, y))
    w, b = D.descend(X, y, rate=0.5, steps=3)
    assert np.isfinite(L.log_loss(w, b, X, y))


def test_softmax_survives_large_scores_and_is_invariant():
    scores = np.array([[1000.0, 999.0, 0.0]])
    assert abs(M.softmax(scores)[0, 0] - np.exp(1) / (1 + np.exp(1))) < 1e-9
    z = np.random.default_rng(0).normal(0, 2, (10, 4))
    assert np.abs(M.softmax(z) - M.softmax(z + 3.7)).max() < 1e-12


def test_xor_needs_the_product():
    rng = np.random.default_rng(3)
    X = rng.uniform(-1, 1, (400, 2))
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
    w, b = D.descend(X, y, rate=0.5, steps=500)
    assert np.mean((X @ w + b > 0) == y) < 0.65
    wide = np.column_stack([X, X[:, 0] * X[:, 1]])
    w, b = D.descend(wide, y, rate=0.5, steps=2000)
    assert np.mean((wide @ w + b > 0) == y) > 0.9
