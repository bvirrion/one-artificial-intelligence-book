"""lab.forecasting: the baselines repeat what they say, simple exponential smoothing is
its recurrence, Holt-Winters reproduces an additive series exactly once its states are
right, the rolling origin never hands a forecaster the future, and MASE and MAPE are
their formulas, MAPE infinite on a missed zero."""
import numpy as np
import pytest
from lab import forecasting as fc

WEEK = np.array([0.0, -2.0, -3.0, -1.0, 1.0, 4.0, 1.0])  # sums to zero


def test_baselines():
    y = np.arange(1.0, 15.0)  # 1..14
    assert np.array_equal(fc.naive(y, 3), [14.0, 14.0, 14.0])
    assert np.array_equal(fc.seasonal_naive(y, 9), [8, 9, 10, 11, 12, 13, 14, 8, 9])
    assert np.array_equal(fc.mean_forecast(y, 2), [7.5, 7.5])
    assert np.array_equal(fc.moving_average(y, 2, k=4), [12.5, 12.5])
    stack = np.stack([y, 2 * y])
    assert fc.seasonal_naive(stack, 5).shape == (2, 5)
    assert np.array_equal(fc.naive(stack, 2)[1], [28.0, 28.0])


def test_ses_is_its_recurrence():
    rng = np.random.default_rng(0)
    y = rng.normal(10, 1, 30)
    lev = fc.ses_levels(y, 0.3)
    manual = y[0]
    for t, v in enumerate(y):
        manual = 0.3 * v + 0.7 * manual
        assert np.isclose(lev[t], manual)
    assert np.array_equal(fc.ses(y, 4, 0.3), np.full(4, lev[-1]))
    both = fc.ses_levels(np.stack([y, y]), np.array([0.3, 0.6]))
    assert np.allclose(both[0], lev) and not np.allclose(both[1], lev)
    assert fc.fit_ses(np.cumsum(rng.normal(0, 1, 300))) > 0.8  # a random walk: follow it
    assert fc.fit_ses(rng.normal(0, 1, 300)) < 0.1  # white noise: average it


def test_holt_winters_reproduces_a_seasonal_series_without_trend():
    y = 50 + np.tile(WEEK, 10)
    for p in ((0.1, 0.0, 0.1), (0.5, 0.05, 0.4)):
        level, trend, _ = fc.holt_winters_states(y, *p)
        assert np.isclose(level, 50) and np.isclose(trend, 0)
        assert np.allclose(fc.holt_winters(y, 10, *p), 50 + np.tile(WEEK, 3)[:10])


def test_holt_winters_learns_a_trend():
    t = np.arange(140.0)
    y = 50 + 0.5 * t + np.tile(WEEK, 20)
    truth = 50 + 0.5 * np.arange(140, 154) + np.tile(WEEK, 2)
    err = np.abs(fc.holt_winters(y, 14, 0.3, 0.1, 0.3) - truth).max()
    assert err < 0.05
    stack = np.stack([y, y + 100])
    assert np.allclose(fc.holt_winters(stack, 14, 0.3, 0.1, 0.3)[1] - 100,
                       fc.holt_winters(y, 14, 0.3, 0.1, 0.3))


def test_fit_holt_winters_picks_from_the_grid():
    rng = np.random.default_rng(1)
    y = 100 + np.tile(WEEK * 10, 12) + rng.normal(0, 1, 84)
    a, b, g = fc.fit_holt_winters(y)
    assert a in fc.HW_GRID[0] and b in fc.HW_GRID[1] and g in fc.HW_GRID[2]


def test_rolling_origin_never_shows_the_future():
    y = np.arange(50.0)
    seen = []

    def spy(history, h):
        seen.append(len(history))
        return np.zeros(h)

    forecast, actual = fc.rolling_origin(y, spy, [20, 30], 5)
    assert seen == [20, 30] and forecast.shape == actual.shape == (2, 5)
    assert np.array_equal(actual[1], np.arange(30.0, 35.0))
    with pytest.raises(ValueError):
        fc.rolling_origin(y, spy, [48], 5)


def test_scores_are_their_formulas():
    history = np.array([1.0, 2.0, 4.0, 7.0])  # seasonal diffs with m = 2: 3, 5
    assert fc.seasonal_scale(history, m=2) == 4.0
    assert np.isclose(fc.mase([10.0, 10.0], [8.0, 14.0], history, m=2), 6 / 2 / 4)
    assert np.isclose(fc.mae([1.0, 2.0], [2.0, 4.0]), 1.5)
    assert np.isclose(fc.mape([2.0, 4.0], [1.0, 5.0]), 100 * (0.5 + 0.25) / 2)
    assert fc.mape([0.0, 4.0], [1.0, 4.0]) == np.inf
    assert fc.mape([0.0, 4.0], [0.0, 5.0]) == pytest.approx(12.5)
