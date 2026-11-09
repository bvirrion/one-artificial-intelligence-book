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


E = load("s01_explode")
R = load("s02_ridge")
C = load("s06_coordinate")
D = load("s10_decompose")


def small():
    rng = np.random.default_rng(0)
    x, y = E.sample(40, rng)
    X = E.powers(x, 6)
    return X / X.std(axis=0), y


def lasso_objective(w, X, y, strength):
    r = y - y.mean() - (X - X.mean(axis=0)) @ w
    return r @ r / (2 * len(y)) + strength * np.abs(w).sum()


def test_ridge_gradient_is_zero_at_its_answer_with_centred_data():
    X, y = small()
    w, _ = R.ridge(X, y, 0.3)
    Xc, yc = X - X.mean(axis=0), y - y.mean()
    assert np.abs(-Xc.T @ (yc - Xc @ w) + 0.3 * w).max() < 1e-9


def test_soft_threshold_is_exact():
    assert C.soft(3.0, 1.0) == 2.0
    assert C.soft(0.5, 1.0) == 0.0
    assert C.soft(-2.0, 0.5) == -1.5


def test_lasso_beats_nearby_points_and_gives_zeros():
    X, y = small()
    w, _, _ = C.lasso(X, y, 0.05, sweeps=5000, tol=1e-9)
    assert np.sum(w == 0) >= 1
    base = lasso_objective(w, X, y, 0.05)
    rng = np.random.default_rng(1)
    assert all(lasso_objective(w + rng.normal(0, 1e-3, 6), X, y, 0.05) >= base - 1e-12 for _ in range(200))
    wrong = np.sign(w) * np.abs(w) * 1.05  # mutant: a slightly larger answer is worse
    assert lasso_objective(wrong, X, y, 0.05) > base


def test_decomposition_adds_up_and_a_mutant_noise_does_not():
    b2, v, error = D.decompose(3.0, datasets=2000)
    assert abs(b2 + v + D.NOISE - error) < 0.002
    assert abs(b2 + v + 2 * D.NOISE - error) > 0.05


def test_variance_falls_and_bias_rises_with_strength():
    low = D.decompose(0.1, datasets=500)
    high = D.decompose(30.0, datasets=500)
    assert low[0] < high[0]
    assert low[1] > high[1]


def test_algebraic_identity_on_a_table():
    rng = np.random.default_rng(2)
    p = rng.normal(size=(50, 7))
    f = rng.normal(size=7)
    left = np.mean((p - f) ** 2)
    right = np.mean((p.mean(axis=0) - f) ** 2) + np.mean(p.var(axis=0))
    assert abs(left - right) < 1e-12
