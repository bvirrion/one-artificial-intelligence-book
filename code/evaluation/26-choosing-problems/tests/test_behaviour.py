"""What ch. 26 relies on: the simulated career agrees with the formula, a perfect free test
keeps every good idea and drops every bad one, and a test as good as a coin gains nothing."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from ideas import YEAR, Idea, Test, career, rate  # noqa: E402


def test_formula_without_test():
    assert abs(rate(Idea()) - YEAR * 0.1 / 30) < 1e-12
    assert abs(career(Idea(), years=1500, seed=3).mean() - rate(Idea())) < 0.06


def test_perfect_free_test():
    perfect = Test(0, 1.0, 1.0)
    assert abs(rate(Idea(), perfect) - YEAR / 30) < 1e-9  # every month spent on a good idea


def test_coin_test_gains_nothing():
    coin = Test(0, 0.5, 0.5)
    assert abs(rate(Idea(), coin) - rate(Idea())) < 1e-12


def test_breakeven():
    p, s, t, days = 0.1, 0.9, 0.8, 30
    c = days * (1 - p) * (s + t - 1)
    assert abs(rate(Idea(), Test(c, s, t)) - rate(Idea())) < 1e-12


def test_other_kind_and_value():
    done = career(Idea(prior=0.0), years=500, other=(1.0, Idea(prior=1.0, value=2.0)))
    assert abs(done.mean() - 2 * YEAR / 30) < 0.2
