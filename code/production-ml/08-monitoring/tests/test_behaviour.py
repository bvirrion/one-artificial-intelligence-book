"""What ch. 8 relies on, checked in CI: a page needs a quiet day before it; a fixed band on a
weekly-cycled count fires on its busy weekday and the weekday-aware band does not; the
budget's band widths; and, on a short shop, a concept shift lowers the block rate and moves
frauds out of the review band."""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from lab.shopworld import features, make_world, weekday
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
import drift_monitor as M  # noqa: E402


def test_pages_need_a_quiet_day():
    fired = pd.Series([False, True, True, False, True, True, True, False])
    assert M.pages(fired).tolist() == [False, True, False, False, True, False, False, False]


@pytest.fixture(scope="module")
def cycled():
    """A count with the shop's weekly cycle and growth, as daily() would give it."""
    days = np.arange(150, 270)
    wd = pd.Series(weekday(days), index=days)
    cycle = np.array([1.15, 1.05, 1.0, 1.0, 1.05, 0.85, 0.9])[wd]
    mean = 700 * cycle * (1 + 0.3 * days / 365)
    rng = np.random.default_rng(0)
    return pd.DataFrame({"orders": rng.poisson(mean), "weekday": wd}, index=days)


def test_fixed_band_fires_on_mondays_weekday_band_does_not(cycled):
    normal = cycled.loc[210:269]
    fixed = M.fixed_band(cycled, "orders").loc[210:269]
    aware = M.weekday_band(cycled, "orders").loc[210:269]
    assert fixed.sum() >= 4 and (normal.weekday[fixed] == 0).mean() >= 0.75
    assert (normal.weekday[aware] == 0).sum() <= 1 and aware.sum() <= 6


def test_budget_widths():
    for k, z in ((1, 1.47), (2, 1.80), (3, 1.98), (12, 2.51)):
        assert round(norm.ppf(1 - M.BUDGET / k / 2), 2) == z


def test_concept_shift_lowers_block_rate_and_empties_review_band():
    w = make_world(seed=2, days=140, users=8_000, volume=300.0,
                   knobs={"drift": 0, "concept": (100, 1.0)})
    o = w.orders
    X, y = features(o), o.is_fraud.to_numpy()
    model = lgb.LGBMClassifier(n_estimators=80, num_leaves=15, n_jobs=1, deterministic=True,
                               force_col_wise=True, verbose=-1, random_state=0)
    model.fit(X[(o.day < 60).to_numpy()], y[(o.day < 60).to_numpy()])
    s = model.predict_proba(X)[:, 1]
    before, after = o.day.between(60, 99).to_numpy(), (o.day >= 100).to_numpy()
    t = float(np.quantile(s[before], 0.985))
    assert (s[after] >= t).mean() < 0.6 * (s[before] >= t).mean()
    low = (s < M.REVIEW) & (y == 1)
    assert low[after].sum() / (y[after] == 1).sum() > low[before].sum() / (y[before] == 1).sum() + 0.2
