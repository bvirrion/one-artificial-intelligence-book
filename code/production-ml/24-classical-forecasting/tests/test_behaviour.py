"""What ch. 24 relies on, checked in CI on small constructed series: the backtest's
origins are six days apart and reach every weekday, `scores` gives MASE per origin and
MAPE over everything, the lag features are the values 14, 21 and 28 days back, and every
fit in the regression backtests and the league table's gradient boosting sees only days
before its origin."""
import ast
from pathlib import Path

import numpy as np
from lab import forecasting, shopworld

HERE = Path(__file__).resolve().parents[1]


def functions(step, names, space):
    """The named functions of a step, defined in `space`, without running the step."""
    tree = ast.parse((HERE / "steps" / f"{step}.py").read_text(encoding="utf8"))
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=keep, type_ignores=[]), step, "exec"), space)
    return space


def constant(step, name):
    tree = ast.parse((HERE / "steps" / f"{step}.py").read_text(encoding="utf8"))
    for n in tree.body:
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == name:
            return eval(compile(ast.Expression(n.value), step, "eval"), {"H": 14})
    raise KeyError(name)


def test_origins_reach_every_weekday():
    origins = constant("s06_backtest", "ORIGINS")
    assert len(origins) == 29 and origins[0] == 548 and origins[-1] + 14 <= 730
    assert set(shopworld.weekday(np.array(origins)).tolist()) == set(range(7))
    for step in ("s07_mase", "s08_shuffled", "s09_tuned_on_test", "s12_league"):
        assert constant(step, "ORIGINS") == origins


def test_scores_on_a_straight_line():
    space = functions("s07_mase", {"scores"},
                      {"np": np, "forecasting": forecasting, "H": 3, "ORIGINS": [20, 25]})
    y = 10 + np.arange(40.0)  # seasonal-naive scale 7; naive errors 1, 2, 3
    per_origin, mape = space["scores"](y, forecasting.naive)
    assert np.allclose(per_origin, [2 / 7, 2 / 7])
    expected = np.mean([h / (10 + o + h - 1) for o in (20, 25) for h in (1, 2, 3)])
    assert np.isclose(mape, 100 * expected)


def test_lag_features():
    z = np.arange(2 * 60, dtype=float).reshape(2, 60)
    space = functions("s08_shuffled", {"rows"},
                      {"np": np, "shopworld": shopworld, "z": z, "LAGS": (14, 21, 28)})
    X = space["rows"]((np.array([1, 0]), np.array([40, 30])))
    assert np.array_equal(X[:, :3], [[z[1, 26], z[1, 19], z[1, 12]],
                                     [z[0, 16], z[0, 9], z[0, 2]]])
    assert np.array_equal(X[:, 3], shopworld.weekday(np.array([40, 30])))


class Spy:
    """A model that records the last day it was fitted on and predicts zeros."""

    def __init__(self, days):
        self.days, self.last = days, []

    def fit(self, X, y):
        self.last.append(int(X[:, 0].max()))
        return self

    def predict(self, X):
        return np.zeros(len(X))


def grid(stores=3, days=80, start=28):
    s, d = np.meshgrid(np.arange(stores), np.arange(start, days), indexing="ij")
    return s.ravel(), d.ravel()


def test_backtests_fit_only_before_the_origin():
    s_all, d_all = grid()
    X = d_all[:, None].astype(float)  # column 0 is the day, for the spy
    base = {"np": np, "d_all": d_all, "s_all": s_all, "target": np.ones(len(d_all)),
            "scale": np.ones((3, 1)), "H": 14, "ORIGINS": [40, 52, 60]}
    for step in ("s10_regression", "s11_holidays", "s12_league"):
        space = functions(step, {"backtest"}, dict(base))
        spy = Spy(d_all)
        assert np.isclose(space["backtest"](spy, X), 1.0)
        assert spy.last == [39, 51, 59]


def test_league_boosting_is_a_forecast_from_the_origin():
    s_all, d_all = grid()
    spy = Spy(d_all)
    space = functions("s12_league", {"boosting"},
                      {"np": np, "d_all": d_all, "s_all": s_all, "H": 14,
                       "y": np.zeros((3, 80)), "calendar": d_all[:, None].astype(float),
                       "target": np.ones(len(d_all)), "scale": np.ones((3, 1)),
                       "model": spy})
    out = space["boosting"](50)
    assert out.shape == (3, 14) and spy.last == [49]
