"""What the chapter claims, run from its steps, with mutants the checks must catch."""
import contextlib
import importlib.util
import io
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


FULL = load("s01_full")
SGD = load("s03_sgd")
SCH = load("s06_decreasing")
WELL = load("s12_two_basins")
X, Y = FULL.make_data(n=5_000)
BEST = FULL.best_loss(X, Y)


def test_gradient_matches_finite_differences():
    w, eps = np.random.default_rng(0).normal(size=20), 1e-6
    numeric = np.array([(FULL.loss(X, Y, w + eps * e) - FULL.loss(X, Y, w - eps * e)) / (2 * eps) for e in np.eye(20)])
    assert np.allclose(FULL.gradient(X, Y, w), numeric, atol=1e-5)


def test_condition_number_about_ten():
    c = np.linalg.eigvalsh(2 * X.T @ X / len(Y))
    assert 8 < c[-1] / c[0] < 13


def test_minibatch_gradient_is_unbiased_and_variance_falls_like_one_over_b():
    rng, w = np.random.default_rng(1), np.zeros(20)
    full = FULL.gradient(X, Y, w)
    spread = {}
    for batch in (1, 16):
        draws = np.array([FULL.gradient(X[i], Y[i], w) for i in rng.integers(0, len(Y), size=(4000, batch))])
        assert np.linalg.norm(draws.mean(axis=0) - full) < 0.1 * np.linalg.norm(full)
        spread[batch] = np.mean(np.sum((draws - full) ** 2, axis=1))
    assert spread[1] / spread[16] == pytest.approx(16, rel=0.15)


def test_sgd_reaches_the_floor_and_the_floor_scales_with_rate():
    floors = {}
    for rate in (0.1, 0.01):
        _, record = SGD.sgd(X, Y, 32, rate, 30, checkpoints=np.arange(25.0, 30.0001, 0.25))
        floors[rate] = np.mean(list(record.values())) - BEST
    assert floors[0.1] / floors[0.01] > 4
    # prediction within a factor of two at the larger rate
    predicted = 0.1 * BEST * np.trace(X.T @ X) / len(Y) / 32
    assert 0.5 < floors[0.1] / predicted < 2


def test_sgd_mutant_ascending_step_fails():
    rng, w = np.random.default_rng(2), np.zeros(20)
    for _ in range(200):
        i = rng.integers(0, len(Y), 32)
        w = w + 0.05 * FULL.gradient(X[i], Y[i], w)
    assert FULL.loss(X, Y, w) > FULL.loss(X, Y, np.zeros(20))


def test_sorted_data_hurt_only_without_shuffling():
    x, y = FULL.make_data()
    order = np.argsort(y)
    xs, ys, best = x[order], y[order], FULL.best_loss(x, y)
    excess = {}
    for shuffle in (True, False):
        _, record = SGD.sgd(xs, ys, 32, 0.03, 1, checkpoints=(0.5,), shuffle=shuffle)
        excess[shuffle] = record[0.5] - best
    assert excess[False] > 10 * excess[True]


def test_decreasing_rate_beats_constant_late():
    _, constant = SCH.sgd_schedule(X, Y, 32, lambda t: 0.1, 20, checkpoints=(20,))
    _, decreasing = SCH.sgd_schedule(X, Y, 32, lambda t: 0.1 / (1 + t / 156), 20, checkpoints=(20,))
    assert decreasing[20] < constant[20]


def test_two_basins_minima():
    grid = np.linspace(-1.5, 1.5, 30_001)
    assert grid[grid < 0][np.argmin(WELL.f(grid[grid < 0]))] == pytest.approx(-1.058, abs=2e-3)
    w, share = WELL.run(0.0, 0.03, steps=500)
    assert w == pytest.approx(0.930, abs=2e-3) and share == 0.0
