"""Every numerical answer in the solutions file, recomputed. Tests that run the XGBoost objective many times are
`reference`: from a cold cache they take minutes, and they reproduce printed digits."""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
EX = HERE / "exercises"
sys.path.insert(0, str(EX))
sys.path.insert(0, str(HERE / "steps"))


def load(name):
    spec = importlib.util.spec_from_file_location(name, EX / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


def test_pi_and_ei():
    m = load("pi_and_ei")
    assert m.scores(*m.POINTS["A"]) == (0.421, 0.00015) and m.scores(*m.POINTS["B"]) == (0.258, 0.00311)


def test_log_share():
    assert load("log_share").shares() == (0.0092, 0.422, 0.692)


def test_copies():
    p = load("copies").posterior
    assert (p(0.0), p(0.001), p(0.01)) == (None, (0.90498, 0.00071), (0.90333, 0.00577))


@pytest.mark.reference
def test_pi_loop():
    assert load("pi_loop").compare() == {"EI": (0.9065, 0.9149, 0.9161, 0.352), "PI": (0.9064, 0.9131, 0.9146, 0.052)}


@pytest.mark.reference
def test_random_needs():
    assert load("random_needs").needs() == {0.9149: (3, 0.0075, 93), 0.9161: (2, 0.005, 139)}


@pytest.mark.reference
def test_fold_noise():
    assert load("fold_noise").noise() == {"random": (0.9155, 0.9175, 0.002), "Bayesian": (0.9182, 0.9169, 0.0019)}


@pytest.mark.reference
def test_ard():
    assert load("ard").fit() == ([0.43, 100.0, 100.0, 0.57], 100.0, 1, 24.5, -15.85)


@pytest.mark.reference
def test_batch():
    assert load("batch").compare() == {24: (0.9149, 0.9119), 40: (0.9161, 0.9157)}


@pytest.mark.reference
def test_weekend():
    w = load("weekend")
    top, rows = w.regret()
    assert top == 0.9182
    assert rows == {10: (0.0117, 0.0117, 1.0, 4, 1), 25: (0.0073, 0.0033, 0.45, 6, 1), 40: (0.0069, 0.0021, 0.3, 9, 1)}
    assert w.by_dimension() == {"random": (0.9109, 0.9113), 20: (0.9133, 0.9159), 100: (0.9114, 0.9129),
                                400: (0.9097, 0.9122)}
