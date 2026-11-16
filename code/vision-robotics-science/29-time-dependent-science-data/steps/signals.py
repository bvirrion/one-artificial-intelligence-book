"""Ch. 29's generated signals with gaps that depend on the value.

    sensor(rng, hours=2000) -> (true, observed): an hourly reading with a daily cycle and slow
        drifts; observed is NaN where the sensor failed, more often the higher the reading
    episodes(rng, n, hours=48) -> (true, observed, label): n generated series, each labelled 1
        if its hidden level spends 6 hours or more above 1.0; readings go missing more often
        when the level is high, and at random as well
    inputs(observed, how) -> (n, hours, k) array for a recurrent network: "mean" fills gaps
        with the mean of what was observed; "indicator" fills forward and adds the missingness
        indicator and the hours since the last reading
"""
import numpy as np


def _drift(rng, shape, keep=0.95):
    x = np.zeros(shape)
    for k in range(1, shape[-1]):
        shock = rng.standard_normal(shape[:-1]) * (1 - keep ** 2) ** 0.5
        x[..., k] = keep * x[..., k - 1] + shock
    return x


def sensor(rng, hours=2000):
    t = np.arange(hours)
    true = 20 + 3 * np.sin(2 * np.pi * t / 24) + 2 * _drift(rng, (hours,))
    fail = 0.8 / (1 + np.exp(-(true - 22) / 0.7))
    return true, np.where(rng.random(hours) < fail, np.nan, true)


def episodes(rng, n, hours=48):
    level = 0.6 * _drift(rng, (n, hours), keep=0.9) + rng.normal(0, 0.5, (n, 1))
    label = ((level > 1.0).sum(1) >= 6).astype(int)
    reading = level + 0.6 * rng.standard_normal((n, hours))
    gone = rng.random((n, hours)) < 0.15 + 0.6 / (1 + np.exp(-(level - 1.0) / 0.3))
    gone[:, 0] = False
    return level, np.where(gone, np.nan, reading), label


def inputs(observed, how):
    seen = ~np.isnan(observed)
    if how == "mean":
        return np.where(seen, observed, np.nanmean(observed))[..., None]
    filled, since = observed.copy(), np.zeros(observed.shape)
    for k in range(1, observed.shape[1]):
        filled[:, k] = np.where(seen[:, k], observed[:, k], filled[:, k - 1])
        since[:, k] = np.where(seen[:, k], 0, since[:, k - 1] + 1)
    return np.stack([filled, (~seen).astype(float), since / 10], -1)
