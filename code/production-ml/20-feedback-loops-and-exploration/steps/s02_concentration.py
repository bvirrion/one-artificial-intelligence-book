"""A recommender retrained every night on the clicks it caused (chapter 20)."""
import numpy as np
from loopshop import N_ITEMS, START, loop, world

greedy = loop()  # sixty nights, cached after the first run


def top_share(counts, top=0.1):
    """The share of the counts taken by the top tenth of items."""
    c = np.sort(counts)[::-1]
    return c[:int(top * len(c))].sum() / c.sum()


def gini(counts):
    """0 when every item gets the same, 1 when one item gets all."""
    c = np.sort(counts)
    n = len(c)
    return 1 - 2 * np.sum(np.cumsum(c) / c.sum()) / n + 1 / n


views = np.bincount(world.log(days=START).item, minlength=N_ITEMS)
print(f"organic views, days 0-59: top tenth of items {top_share(views):.3f}, "
      f"gini {gini(views):.3f}")
print("night   top tenth   items shown   ever shown   gini so far")
ever = np.zeros(N_ITEMS)
for night, slates in enumerate(greedy["slates"]):
    counts = np.bincount(slates.ravel(), minlength=N_ITEMS)
    ever += counts
    if night in (0, 10, 20, 30, 40, 50, 59):
        print(f"{night:5d}   {top_share(counts):9.3f}   {(counts > 0).mean():11.3f}   "
              f"{(ever > 0).mean():10.3f}   {gini(ever):11.3f}")
