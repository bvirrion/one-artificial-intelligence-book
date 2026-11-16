"""What ch. 23 relies on, checked in CI on small constructed panels: the growth
comparison is the difference in differences of period means, each estimator recovers a
planted effect when its assumption holds, own trends removes a linear trend gap, the
event study is zero in the base week, and the Wald estimator is the ratio of the two
differences, with the steps' functions agreeing with promo.py."""
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import promo  # noqa: E402


def functions(step, names, space):
    """The named functions of a step, defined in `space`, without running the step."""
    tree = ast.parse((HERE / "steps" / f"{step}.py").read_text(encoding="utf8"))
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=keep, type_ignores=[]), step, "exec"), space)
    return space


def panel(effect=0.1, growth_gap=0.0, markets=30, seed=0):
    """Log orders = level + growth * week / 52 + effect after week 30 if treated."""
    rng = np.random.default_rng(seed)
    treated = np.arange(markets) % 2
    g = 0.1 + growth_gap * treated + rng.normal(0, 0.01, markets)
    rows = []
    for m in range(markets):
        w = np.arange(52)
        y = 7.5 + g[m] * w / 52 + effect * treated[m] * (w >= 30) + rng.normal(0, 0.01, 52)
        rows.append(pd.DataFrame({"market": m, "week": w, "log_orders": y,
                                  "orders": np.exp(y), "treated": treated[m],
                                  "post": (w >= 30).astype(int), "size": 2000.0,
                                  "past_growth": g[m]}))
    return pd.concat(rows, ignore_index=True)


def test_growth_comparison_is_did_of_period_means():
    p = panel()
    m = promo.prepare(p)
    means = p.groupby(["treated", "post"]).log_orders.mean().unstack()
    did = (means.loc[1, 1] - means.loc[1, 0]) - (means.loc[0, 1] - means.loc[0, 0])
    assert np.isclose(promo.naive_change(m), did)
    assert abs(promo.naive_change(m) - 0.1) < 0.01


def test_estimators_recover_the_effect_under_their_assumptions():
    m = promo.prepare(panel(growth_gap=0.1))
    assert abs(promo.naive_change(m) - 0.1 - 0.1 * 0.5) < 0.01  # the trend bias
    assert abs(promo.trend_change(m) - 0.1) < 0.01
    assert abs(promo.adjusted(m, cols=("past_growth",)) - 0.1) < 0.01


def test_step_functions_match_promo():
    p = panel(growth_gap=0.05, seed=1)
    m = promo.prepare(p)
    f = functions("s07_trends", {"naive_change", "adjusted", "detrended",
                                 "trend_change"}, {"np": np, "pd": pd})
    assert np.isclose(f["naive_change"](m), promo.naive_change(m))
    assert np.isclose(f["adjusted"](m), promo.adjusted(m))
    assert np.allclose(f["detrended"](p), m.departure)


def test_event_study_base_week_is_zero():
    gap, half = promo.event_study(panel())
    assert gap[29] == 0 and half[29] == 0
    assert abs(gap[40] - 0.1) < 0.02 and abs(gap[10]) < 0.02


def test_weights_balance_a_planted_selection():
    rng = np.random.default_rng(3)
    n = 400
    x = rng.normal(0, 1, n)
    t = (rng.random(n) < 1 / (1 + np.exp(-x))).astype(int)
    m = pd.DataFrame({"past_growth": x, "treated": t, "change": 0.2 * x + 0.1 * t})
    assert abs(promo.weighted(m) - 0.1) < 0.03
    assert abs(m[t == 1].change.mean() - m[t == 0].change.mean() - 0.1) > 0.05


def test_wald_is_the_ratio():
    f = functions("s11_wald", {"wald"}, {})
    t = pd.DataFrame({"Z": [1, 1, 0, 0], "D": [1, 0, 0, 0], "Y": [10.0, 4.0, 4.0, 2.0]})
    assert np.isclose(f["wald"](t), ((7 - 3) / 1) / 0.5)
