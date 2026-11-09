"""Results over seeds, taught in Book 4, chapter 6."""

import numpy as np


def run_seeds(fn, seeds):
    """One result per seed. Nothing is ever reported from a single seed."""
    return [fn(seed) for seed in seeds]


def iqm(xs):
    """The interquartile mean: the mean of the middle half of the sorted values."""
    xs = np.sort(np.asarray(xs, float))
    cut = xs.size // 4
    return float(xs[cut : xs.size - cut].mean())


def bootstrap_ci(xs, stat=iqm, n=1000, level=0.95, seed=0):
    """A percentile bootstrap interval for a statistic of xs."""
    xs = np.asarray(xs, float)
    rng = np.random.default_rng(seed)
    values = np.sort([stat(rng.choice(xs, xs.size)) for _ in range(n)])
    tail = (1 - level) / 2
    return float(values[int(tail * n)]), float(values[min(int((1 - tail) * n), n - 1)])


def curve_band(curves, low=25, high=75):
    """Median and a percentile band of curves of equal length, one row per seed."""
    curves = np.asarray(curves, float)
    return np.median(curves, axis=0), np.percentile(curves, low, axis=0), np.percentile(curves, high, axis=0)
