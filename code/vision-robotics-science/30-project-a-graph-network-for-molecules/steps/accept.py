"""The project's acceptance test, written before any model: on the scaffold split's test
molecules, the graph network's mean absolute error must be below the baseline's, the paired
difference's 95 % bootstrap interval must exclude zero, and that must hold for every seed."""
import numpy as np


def paired_interval(base, model, draws=2000, seed=0):
    """Mean of base - model over the same molecules, and a 95 % interval from resampling
    the molecules (Book 11, chapter 2): positive means the model's errors are smaller."""
    diff = np.asarray(base) - np.asarray(model)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (draws, len(diff)))].mean(1)
    return diff.mean(), np.quantile(means, 0.025), np.quantile(means, 0.975)


def acceptance(base, by_seed):
    """base: the baseline's absolute errors; by_seed: the network's, one array per seed.
    Returns (passed, rows), one row (mean, low, high) per seed."""
    rows = [paired_interval(base, errs) for errs in by_seed]
    return all(low > 0 for _, low, _ in rows), rows
