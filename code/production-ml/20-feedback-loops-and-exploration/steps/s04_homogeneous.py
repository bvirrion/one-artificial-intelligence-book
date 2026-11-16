"""A recommender retrained every night on the clicks it caused (chapter 20)."""
import numpy as np
from loopshop import N_ITEMS, START, loop, world

greedy = loop()  # sixty nights, cached after the first run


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
print("night   slots on popular items   best items popular   "
      "slates in common   best items in common")
for night in (0, 20, 40, 59):
    users, slates, day = greedy["users"][night], greedy["slates"][night], START + night
    truth = world.utility(users, np.arange(N_ITEMS), day)
    truth[:, world.launch > day] = 0.0
    best = np.argsort(-truth, axis=1)[:, :10]  # each user's ten best, by the truth
    print(f"{night:5d}   {np.isin(slates, popular).mean():22.3f}   "
          f"{np.isin(best, popular).mean():18.3f}   {overlap(slates):16.3f}   "
          f"{overlap(best):20.3f}")
