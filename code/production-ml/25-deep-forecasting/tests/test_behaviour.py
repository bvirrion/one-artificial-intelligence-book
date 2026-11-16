"""What ch. 25 relies on, checked in CI on the generated panel and small constructed
inputs: the origins are 14 days apart and every forecast window lies inside the panel;
the honest scale reads only the 91 days before the origin while the leaky one reads the
future; the lag features are missing before a launch and equal the scaled values after;
`local_hw` keeps each series' own setting by one-step error; MASE skips short series;
and the global models fit only on days before their origin."""
import sys
from pathlib import Path

import numpy as np
from lab import forecasting

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import demand  # noqa: E402


def test_origins():
    assert demand.ORIGINS == (646, 660, 674, 688, 702)
    assert np.all(np.diff(demand.ORIGINS) == demand.H)
    assert demand.ORIGINS[-1] + demand.H <= 730 and min(demand.LAGS) >= demand.H


def test_honest_scale_ignores_the_future():
    o = 674
    honest, leaky = demand.scale(o), demand.scale(o, leak=True)
    on = demand.ON_SALE[:, o - 91:o]
    expected = (demand.Y[:, o - 91:o] * on).sum(1) / np.maximum(on.sum(1), 1) + 0.1
    assert np.allclose(honest, expected)
    saved = demand.Y.copy()
    try:
        demand.Y[:, o:] *= 3
        assert np.allclose(demand.scale(o), honest)
        assert not np.allclose(demand.scale(o, leak=True), leaky)
    finally:
        demand.Y[:] = saved


def test_lags_missing_before_launch():
    z = demand.Y / demand.scale(674)[:, None]
    item = 30  # launched on day 653
    s = np.array([item, item, item])  # store 0
    d = np.array([660, 670, 700])
    X = demand.features(z, s, d, ids=True)
    assert np.isnan(X[0, :3]).all()  # days 646, 639, 632: before the launch
    assert np.isnan(X[1, 1]) and np.isnan(X[1, 2]) and X[1, 0] == z[item, 656]
    assert np.array_equal(X[2, :3], [z[item, 686], z[item, 679], z[item, 672]])
    assert np.isclose(X[2, 3], z[item, 659:687].mean())
    assert np.array_equal(X[:, 10], d - 653) and np.array_equal(X[:, 11:], [[30, 0]] * 3)


def test_local_hw_keeps_each_series_best_setting():
    rng = np.random.default_rng(0)
    t = np.arange(84)
    x = np.stack([20 + 5 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 1, 84),
                  50 + 0.3 * t + rng.normal(0, 4, 84)])
    sse = demand.one_step_sse(x)
    for k in (0, 7, 59):
        a, b, g = demand.COMBOS[k]
        assert np.allclose(sse[k], [forecasting._one_step_sse(row, a, b, g, 7, 28)
                                    for row in x])
    best = demand.COMBOS[sse.argmin(axis=0)]
    got = demand.local_hw(x, 5)
    for i in range(2):
        assert np.allclose(got[i], forecasting.holt_winters(x[i], 5, *best[i]))


def test_mase_skips_short_series():
    m = demand.mase(demand.ACTUAL)  # a perfect forecast
    item0 = demand.ITEM == 0  # launched on day 667
    assert np.isnan(m[:2, item0]).all()  # 646 and 660: before the launch
    assert np.isnan(m[2, item0]).all()  # 674: seven days on sale
    assert np.nanmax(m) == 0.0


class Spy:
    """A LightGBM stand-in: records the latest day of every fit and predicts zeros."""

    last = []

    def __init__(self, **kwargs):
        pass

    def fit(self, X, y, **kwargs):
        Spy.last.append(int(X[:, 0].max()))
        return self

    def predict(self, X):
        return np.zeros(len(X))


def test_gbm_fits_only_before_the_origin(monkeypatch):
    monkeypatch.setattr(demand.lgb, "LGBMRegressor", Spy)
    monkeypatch.setattr(demand, "features", lambda z, s, d, ids=False: d[:, None] * 1.0)
    Spy.last = []
    demand._gbm(demand.KINDS["gbm"][0])
    assert Spy.last == [o - 1 for o in demand.ORIGINS]


def test_network_targets_end_before_the_origin(monkeypatch):
    seen, grid = [], demand.grid

    def small_grid(days):
        seen.append(int(days.max()))
        s, d = grid(days)
        keep = (s == 1) | (s == 2)  # two series on sale all along: one batch or so
        return s[keep], d[keep]

    monkeypatch.setattr(demand, "grid", small_grid)
    monkeypatch.setattr(demand, "ORIGINS", (646,))
    demand._mlp({"scaled": True, "epochs": 1, "lr": 1e-3})
    assert seen[0] + demand.H - 1 == 645  # the last target day is the day before


def test_windows_read_only_the_past():
    z = np.tile(np.arange(730.0), (len(demand.Y), 1))
    s, t = np.array([75 * 3 + 5, 7]), np.array([500, 640])
    X = demand.windows(z, s, t)
    assert np.array_equal(X[:, :28], [np.arange(472, 500), np.arange(612, 640)])
