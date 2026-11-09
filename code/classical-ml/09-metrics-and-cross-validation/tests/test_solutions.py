"""Every numerical answer in the solutions file, recomputed."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
EX = HERE / "exercises"
sys.path.insert(0, str(EX))
sys.path.insert(0, str(HERE / "steps"))


def load(name):
    spec = importlib.util.spec_from_file_location(name, EX / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_by_hand():
    precision, recall, f1 = load("by_hand").main()[:3]
    assert (round(precision, 3), round(recall, 3), round(f1, 3)) == (0.6, 0.75, 0.667)


def test_pairs_proof():
    mine, library = load("pairs_proof").main()
    assert round(mine, 4) == round(library, 4) == 0.7222


def test_formula_is_exact_at_half():
    W = load("wolf")
    assert abs(W.precision_formula(0.8, 0.9, 0.5) - 0.8 / 0.9) < 1e-12
    star = W.coin_flip(0.581, 0.9635)
    assert abs(W.precision_formula(0.581, 0.9635, star) - 0.5) < 1e-12


def test_formula_catches_missing_prior():
    W = load("wolf")
    assert abs(W.precision_formula(0.8, 0.9, 0.05) - 0.8 / 0.9) > 0.3


def test_interview_three():
    assert abs(0.95 / (0.95 + 0.005 * 9999) - 0.0187) < 0.0005


def test_interview_five():
    draws = np.random.default_rng(0).normal(size=(4000, 200)).max(axis=1)
    assert abs(draws.mean() - 2.75) < 0.03
    assert abs(np.sqrt(0.09 / 500) * draws.mean() - 0.037) < 0.001


@pytest.mark.reference
def test_wolf_table():
    W = load("wolf")
    a, b, star, rows = W.table()
    assert (round(a, 3), round(b, 3), round(star, 4)) == (0.581, 0.963, 0.0592)
    assert all(abs(row[1] - row[2]) < 0.005 for row in rows)
    bills, never = W.bills()
    assert round(never) == 195600
    assert min(bill for _, bill in bills) == pytest.approx(86322, abs=1)


@pytest.mark.reference
def test_other_exercises():
    best = load("calibrated_cost").main()
    assert round(best[3]) == 21742
    assert round(best[4]) == 48412
    assert round(load("how_many_folds").main()[2][1], 4) == 0.978
    assert round(load("base_rate").main()[0], 3) == 0.656
