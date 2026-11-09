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


A = load("s13_audit")
S = load("s08_selected")
P = load("s09_pipeline")


def test_counts_add_up():
    frame = load("s01_rentals").rentals(hours=500)
    assert (frame["casual"] + frame["registered"] == frame["count"]).all()


def test_copies_counts_only_across_the_split():
    X = np.arange(20.0).reshape(10, 2)
    X = np.r_[X, X[:3]]
    assert A.copies(X, np.arange(10), np.arange(10, 13)) == 3
    assert A.copies(X, np.arange(3, 10), np.arange(10, 13)) == 0


def test_alone_finds_a_planted_column():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 600)
    X = np.c_[rng.normal(size=(600, 3)), y + 0.01 * rng.normal(size=600)]
    assert A.alone(X, y, np.arange(400), np.arange(400, 600)) > 0.99
    assert A.alone(X[:, :3], y, np.arange(400), np.arange(400, 600)) < 0.65


def test_adversarial_sees_a_shift_and_not_a_shuffle():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1000, 3))
    assert abs(A.train_against_test(X, np.arange(500), np.arange(500, 1000)) - 0.5) < 0.08
    X[500:] += 3
    assert A.train_against_test(X, np.arange(500), np.arange(500, 1000)) > 0.95


def test_selection_inside_folds_is_chance_on_noise():
    inside = np.mean([P.selected_inside(*S.noise(seed, 100, 500)) for seed in range(4)])
    first = np.mean([S.selected_first(*S.noise(seed, 100, 500)) for seed in range(4)])
    assert abs(inside - 0.5) < 0.12
    assert first > 0.75


def test_permutation_flag_catches_the_selection_mutant():
    X, y = S.noise(0, 100, 500)
    shuffled = np.random.default_rng(1).permutation(y)
    assert S.selected_first(X, shuffled) > 0.6
    assert P.selected_inside(X, shuffled) < 0.6


def test_flags_are_exact_at_the_thresholds():
    base = {"alone": 0.5, "permuted": 0.5, "adversarial": 0.5, "copies": 0, "group gap": 0.0}
    assert A.flags(base) == ["none"]
    assert A.flags({**base, "alone": 0.95}) == ["column"]
    assert A.flags({**base, "permuted": 0.9}) == ["permutation"]
    assert A.flags({**base, "adversarial": 0.9}) == ["shift"]
    assert A.flags({**base, "copies": 1}) == ["copies"]
    assert A.flags({**base, "group gap": 0.1}) == ["groups"]
