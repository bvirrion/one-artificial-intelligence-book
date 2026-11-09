"""A simulated large run's telemetry, one value per step: the loss, the gradient norm and the time each step ends.
A clean run has noise and harmless spikes that recover within a few dozen steps; a faulty run adds one fault at a
chosen step. Simulated: no large run was available, and the shapes are chosen, not measured."""
import numpy as np

STEP = 10.0  # seconds a step takes
WEEK = 7 * 24 * 3600 // int(STEP)  # 60,480 steps


def clean(seed, steps=WEEK):
    rng = np.random.default_rng(seed)
    t = np.arange(steps)
    loss = 2.0 + 0.5 * np.exp(-t / 20_000) + 0.02 * rng.standard_normal(steps)
    gnorm = 0.25 * np.exp(0.2 * rng.standard_normal(steps))
    for at in np.flatnonzero(rng.random(steps) < 1 / 3000):  # a harmless spike, about 20 a week
        k = np.arange(at, min(at + 40, steps))
        height = rng.exponential(0.15)
        loss[k] += height * np.exp(-(k - at) / 6)
        gnorm[k] *= 1 + 40 * height * np.exp(-(k - at) / 3)
    ends = np.cumsum(STEP + rng.exponential(0.2, steps))  # when each step ends, in seconds
    return {"loss": loss, "gnorm": gnorm, "time": ends}


def faulty(seed, kind, at, steps=WEEK):
    """A clean run with one fault from step `at`: the loss climbs, jumps or turns NaN; the steps stop for an hour, or
    each takes 30 per cent longer."""
    run = clean(seed, steps)
    after = np.arange(steps - at)
    if kind == "climb":
        run["loss"][at:] += 0.0005 * after
        run["gnorm"][at:] *= 1 + 0.01 * after
    elif kind == "jump":
        run["loss"][at:] += 0.15
    elif kind == "nan":
        run["loss"][at:] = run["gnorm"][at:] = np.nan
    elif kind == "stall":
        run["time"][at:] += 3600
    elif kind == "slow":
        run["time"][at:] += 0.3 * STEP * (after + 1)  # every step from `at` takes 30 per cent longer
    return run


def window_mean(x, lo, hi):
    """For every step i, the mean of x over the lo - hi steps (i - lo, i - hi]; NaN where the window is not yet full."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    i = np.arange(len(x))
    out = np.full(len(x), np.nan)
    ok = i >= lo
    out[ok] = (c[i[ok] - hi + 1] - c[i[ok] - lo + 1]) / (lo - hi)
    return out


def episodes(firing):
    """The steps at which an alert starts firing: each run of consecutive firing steps counts once."""
    firing = np.asarray(firing, dtype=bool)
    return np.flatnonzero(firing & ~np.concatenate([[False], firing[:-1]]))
