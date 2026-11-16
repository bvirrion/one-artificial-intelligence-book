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
    """Clicks and true value, night by night, as sums over ten-night stretches."""
    clicks = run["click"].sum(axis=(1, 2)) / run["click"].shape[1]
    value = run["value"].mean(axis=1) / run["best"].mean(axis=1)
    return clicks, value


g_clicks, g_value = summary(greedy)
print("against greedy       clicks per slate      value, share of best")
print("                     0-9      50-59      0-9      50-59    all 60")
for name, run in (("epsilon 0.05", epsilon), ("thompson", thompson)):
    c, v = (x - g for x, g in zip(summary(run), (g_clicks, g_value), strict=True))
    print(f"  {name:14s} {c[:10].mean():8.3f} {c[-10:].mean():9.3f} "
          f"{v[:10].mean():9.4f} {v[-10:].mean():9.4f} {v.mean():9.4f}")
    ahead = np.convolve(v, np.ones(10) / 10, mode="valid") > 0
    if ahead.any():
        print(f"  {'':14s} ahead on ten-night means from nights "
              f"{np.argmax(ahead)}-{np.argmax(ahead) + 9} on")
