"""Classical forecasting for chapters 24 and 25 of Book 15: baselines, exponential
smoothing written out, a rolling-origin backtest and the scores that go with it.

Series are numpy arrays whose last axis is time; every function works on one series
(shape (t,)) or on a stack of them (shape (..., t)) at once. A forecaster is any
function f(history, h) returning the next h values, shape (..., h). Nothing here looks
at data after the forecast origin unless it is handed them."""
from __future__ import annotations

import itertools

import numpy as np

__all__ = ["naive", "seasonal_naive", "mean_forecast", "moving_average", "ses_levels",
           "ses", "fit_ses", "holt_winters_states", "holt_winters", "fit_holt_winters",
           "rolling_origin", "mae", "mase", "mape", "seasonal_scale"]


def naive(y, h: int):
    """Every future value equals the last observed one."""
    y = np.asarray(y, dtype=float)
    return np.repeat(y[..., -1:], h, axis=-1)


def seasonal_naive(y, h: int, m: int = 7):
    """Each future value equals the value one season (m steps) before it."""
    y = np.asarray(y, dtype=float)
    last = y[..., -m:]
    return np.concatenate([last] * (h // m + 1), axis=-1)[..., :h]


def mean_forecast(y, h: int):
    """Every future value equals the mean of the whole history."""
    y = np.asarray(y, dtype=float)
    return np.repeat(y.mean(axis=-1, keepdims=True), h, axis=-1)


def moving_average(y, h: int, k: int = 28):
    """Every future value equals the mean of the last k values."""
    y = np.asarray(y, dtype=float)
    return np.repeat(y[..., -k:].mean(axis=-1, keepdims=True), h, axis=-1)


def ses_levels(y, alpha):
    """Simple exponential smoothing's level after each observation:
    l_t = alpha y_t + (1 - alpha) l_{t-1}, started at the first value. `alpha` may be an
    array broadcasting against the series' leading axes."""
    y = np.asarray(y, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    level = np.broadcast_to(y[..., 0], np.broadcast_shapes(alpha.shape, y.shape[:-1]))
    out = np.empty(level.shape + (y.shape[-1],))
    level = level.copy()
    for t in range(y.shape[-1]):
        level = alpha * y[..., t] + (1 - alpha) * level
        out[..., t] = level
    return out


def ses(y, h: int, alpha: float):
    """The flat forecast at the last level."""
    return np.repeat(ses_levels(y, alpha)[..., -1:], h, axis=-1)


SES_GRID = np.linspace(0.02, 0.98, 49)


def fit_ses(y, grid=SES_GRID):
    """The alpha with the smallest one-step-ahead squared error on y, per series."""
    y = np.asarray(y, dtype=float)
    a = np.asarray(grid).reshape((-1,) + (1,) * (y.ndim - 1))
    lev = ses_levels(y, a)  # (grid, ..., t)
    err = ((y[..., 1:] - lev[..., :-1]) ** 2).sum(axis=-1)
    return np.asarray(grid)[err.argmin(axis=0)]


def holt_winters_states(y, alpha, beta, gamma, m: int = 7):
    """Additive Holt-Winters: level, trend and m seasonal terms after each observation.
        l_t = alpha (y_t - s_{t-m}) + (1 - alpha)(l_{t-1} + b_{t-1})
        b_t = beta (l_t - l_{t-1}) + (1 - beta) b_{t-1}
        s_t = gamma (y_t - l_t) + (1 - gamma) s_{t-m}
    Started from the first two seasons: level their first season's mean, trend the
    change in seasonal means over one season, seasonal terms the first season's
    deviations. Returns (level, trend, season) after the last observation; season has
    shape (..., m) and season[..., j] is the term for the step j + 1 after the end."""
    y = np.asarray(y, dtype=float)
    p = [np.asarray(v, dtype=float) for v in (alpha, beta, gamma)]
    shape = np.broadcast_shapes(*(v.shape for v in p), y.shape[:-1])
    first, second = y[..., :m].mean(axis=-1), y[..., m:2 * m].mean(axis=-1)
    level = np.broadcast_to(first, shape).copy()
    trend = np.broadcast_to((second - first) / m, shape).copy()
    season = np.broadcast_to(y[..., :m] - first[..., None], shape + (m,)).copy()
    level = level + trend * (m - 1) / 2  # the level at the end of the first season
    a, b, g = p
    for t in range(m, y.shape[-1]):
        j = t % m
        prev = level
        level = a * (y[..., t] - season[..., j]) + (1 - a) * (level + trend)
        trend = b * (level - prev) + (1 - b) * trend
        season[..., j] = g * (y[..., t] - level) + (1 - g) * season[..., j]
    n = y.shape[-1]
    order = (np.arange(m) + n) % m  # the season index of steps 1..m after the end
    return level, trend, season[..., order]


def holt_winters(y, h: int, alpha: float, beta: float, gamma: float, m: int = 7):
    """The forecast l + k b + s for k = 1..h."""
    level, trend, season = holt_winters_states(y, alpha, beta, gamma, m)
    k = np.arange(1, h + 1)
    s = season[..., (k - 1) % m]
    return level[..., None] + trend[..., None] * k + s


HW_GRID = (np.array([0.05, 0.1, 0.2, 0.3, 0.5]), np.array([0.0, 0.01, 0.05]),
           np.array([0.05, 0.1, 0.2, 0.4]))


def fit_holt_winters(y, m: int = 7, grid=HW_GRID, start: int | None = None):
    """(alpha, beta, gamma) from the grid with the smallest one-step-ahead squared
    error on y from step `start` (default 4 m) on, the same for every series in the
    stack (their errors summed)."""
    y = np.asarray(y, dtype=float)
    start = 4 * m if start is None else start
    best, combos = None, list(itertools.product(*grid))
    for a, b, g in combos:
        err = _one_step_sse(y, a, b, g, m, start)
        if best is None or err < best[0]:
            best = (err, (float(a), float(b), float(g)))
    return best[1]


def _one_step_sse(y, a, b, g, m, start):
    first, second = y[..., :m].mean(axis=-1), y[..., m:2 * m].mean(axis=-1)
    trend = (second - first) / m
    level = first + trend * (m - 1) / 2
    season = y[..., :m] - first[..., None]
    sse = 0.0
    for t in range(m, y.shape[-1]):
        j = t % m
        pred = level + trend + season[..., j]
        if t >= start:
            sse += float(((y[..., t] - pred) ** 2).sum())
        prev = level
        level = a * (y[..., t] - season[..., j]) + (1 - a) * (level + trend)
        trend = b * (level - prev) + (1 - b) * trend
        season[..., j] = g * (y[..., t] - level) + (1 - g) * season[..., j]
    return sse


def rolling_origin(y, forecaster, origins, h: int):
    """Forecasts from each origin o, made from y[..., :o] only: shape
    (len(origins), ..., h), with the matching actuals y[..., o:o + h]."""
    y = np.asarray(y, dtype=float)
    fc, actual = [], []
    for o in origins:
        if o + h > y.shape[-1]:
            raise ValueError(f"origin {o} + horizon {h} runs past the series")
        fc.append(np.asarray(forecaster(y[..., :o], h), dtype=float))
        actual.append(y[..., o:o + h])
    return np.stack(fc), np.stack(actual)


def mae(actual, forecast, axis=None):
    return np.abs(np.asarray(actual) - np.asarray(forecast)).mean(axis=axis)


def seasonal_scale(history, m: int = 7):
    """The in-sample mean absolute error of the seasonal naive forecast one step ahead,
    MASE's denominator, per series."""
    history = np.asarray(history, dtype=float)
    return np.abs(history[..., m:] - history[..., :-m]).mean(axis=-1)


def mase(actual, forecast, history, m: int = 7):
    """Mean absolute scaled error: the absolute errors divided by the history's
    seasonal-naive scale, per series; averaged over the last axis (the horizon)."""
    scale = seasonal_scale(history, m)
    return (np.abs(np.asarray(actual) - np.asarray(forecast)) / scale[..., None]).mean(axis=-1)


def mape(actual, forecast):
    """Mean absolute percentage error, in percent, over every value. A zero actual
    gives an infinite term unless the forecast is zero too (then the term is 0), so one
    missed zero day makes the whole score infinite, as the formula says."""
    actual, forecast = np.asarray(actual, dtype=float), np.asarray(forecast, dtype=float)
    err = np.abs(actual - forecast)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(err == 0, 0.0, err / np.abs(actual))
    return 100 * np.mean(terms)
