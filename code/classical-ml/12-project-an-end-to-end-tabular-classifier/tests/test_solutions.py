"""Every numerical answer in the solutions file, recomputed."""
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


def test_break_even_arithmetic():
    B = load("beat_everyone")
    a, b, p = 0.571, 0.566, 0.308
    assert round(5 * b * (1 - p), 2) == 1.96
    assert round((1 - a) * p * 35, 2) == 4.62
    assert abs(1000 * (B.per_row(a, b, p) - (p * 40 - 5)) + 2660) < 15


def test_corrected_odds_identity():
    P = load("prior")
    assert abs(P.corrected(0.3, 0.2, 0.2) - 0.3) < 1e-12
    assert P.corrected(0.074, 0.07, 0.136) > 0.13


@pytest.mark.reference
def test_sentinel_fit():
    slope, rates, truth = load("sentinel_fit").main()
    assert round(slope, 3) == -0.217
    assert [round(r, 3) for r in rates] == [0.060, 0.059, 0.033]
    assert [round(t, 3) for t in truth] == [0.286, 0.126, 0.123]


@pytest.mark.reference
def test_gig():
    n, share, predicted, other_predicted, other_share = load("gig").main()
    assert (n, round(share, 3), round(predicted, 3)) == (388, 0.284, 0.107)


@pytest.mark.reference
def test_folds_and_prior():
    rows = load("calibration_by_fold").main()
    assert [round(r[1], 3) for r in rows] == [0.070, 0.081, 0.071, 0.198, 0.306]
    prior = load("prior").main()
    assert round(prior[0][4]) == 909 and round(prior[1][4]) == 7319


@pytest.mark.reference
def test_beat_and_budget():
    a, b, p, model, everyone = load("beat_everyone").main()
    assert (round(a, 3), round(b, 3), round(p, 3), round(model), round(everyone)) == (0.571, 0.566, 0.308, 4649, 7315)
    best, rows = load("budget").main()
    assert round(rows["corrected odds, 1/8"][0]) == 5514
    assert round(rows["the leaky model's promise"][0]) == 9003


@pytest.mark.reference
def test_fresh_and_power():
    boot, fresh, mean = load("fresh").main()
    assert boot > fresh
    rows = load("acceptance_power").main()
    assert all(not failures for _, _, failures in rows)
