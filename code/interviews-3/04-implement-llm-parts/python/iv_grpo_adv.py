import numpy as np


def group_advantages(rewards, group, eps=1e-6):
    """Group-relative advantages: each reward minus its group's mean, divided by
    the group's standard deviation. rewards (n,), group (n,) integer group ids.
    A group whose rewards are all equal gets zeros: nothing to learn from it."""
    rewards = np.asarray(rewards, dtype=float)
    _, g = np.unique(group, return_inverse=True)
    count = np.bincount(g)
    mean = np.bincount(g, rewards) / count
    var = np.bincount(g, (rewards - mean[g]) ** 2) / count
    return (rewards - mean[g]) / (np.sqrt(var[g]) + eps)
