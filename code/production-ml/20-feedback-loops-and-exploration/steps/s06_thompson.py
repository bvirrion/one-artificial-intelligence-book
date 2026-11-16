"""A recommender retrained every night on the clicks it caused (chapter 20)."""
import numpy as np
from loopshop import N_ITEMS, START, loop, world

greedy = loop()  # sixty nights, cached after the first run
epsilon = loop(eps=0.05)  # each slot, with chance 0.05, a uniformly random item
thompson = loop(sigma=1.0)  # item factors drawn from their posterior each night


def top_share(counts, top=0.1):
    """The share of the counts taken by the top tenth of items."""
    c = np.sort(counts)[::-1]
    return c[:int(top * len(c))].sum() / c.sum()


def overlap(slates, pairs=5_000, seed=0):
    """The mean share of items two random users' slates have in common."""
    rng = np.random.default_rng(seed)
    a, b = rng.integers(0, len(slates), (2, pairs))
    same = (slates[a][:, :, None] == slates[b][:, None, :]).any(axis=2)
    return same.mean()


views = np.bincount(world.log(days=START).item, minlength=N_ITEMS)
popular = np.argsort(-views)[:N_ITEMS // 10]  # most viewed organically


def summary(run):
    """Clicks and true value over the last ten nights; exposure on the last."""
    clicks = run["click"][-10:].sum(axis=(1, 2)).mean() / run["click"].shape[1]
    value = run["value"][-10:].mean() / run["best"][-10:].mean()
    last = run["slates"][-1]
    counts = np.bincount(last.ravel(), minlength=N_ITEMS)
    ever = np.unique(run["slates"]).size / N_ITEMS
    return (f"{clicks:7.3f} {value:7.3f} {top_share(counts):9.3f} {ever:7.3f} "
            f"{np.isin(last, popular).mean():9.3f} {overlap(last):8.3f}")


print("last ten nights  clicks   value   top tenth    ever   popular   common")
for name, run in (("greedy", greedy), ("epsilon 0.05", epsilon),
                  ("thompson", thompson)):
    print(f"  {name:14s} {summary(run)}")
