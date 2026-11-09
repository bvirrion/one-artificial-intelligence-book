"""Exercise 5: an LRU cache before a slow tier, from 10 % to 100 % of the data, with a new shuffle each epoch."""
from collections import OrderedDict

import numpy as np

ITEMS, EPOCHS = 7_521, 5  # the windows of s01, read for five epochs


def lru_hits(size, seed=0):
    """Hits over epochs 2 to EPOCHS of an LRU cache of `size` items; every epoch a new permutation."""
    rng, cache, hits = np.random.default_rng(seed), OrderedDict(), 0
    for epoch in range(EPOCHS):
        for key in rng.permutation(ITEMS).tolist():
            if key in cache:
                cache.move_to_end(key)
                hits += epoch > 0
            else:
                cache[key] = None
                if len(cache) > size:
                    cache.popitem(last=False)
    return hits / (ITEMS * (EPOCHS - 1))


print("cache, % of the data   hit rate   hit rate / cache fraction   fetched from the slow tier")
for fraction in (0.1, 0.2, 0.35, 0.5, 0.7, 0.9, 1.0):
    rate = lru_hits(int(fraction * ITEMS))
    print(f"{fraction:20.0%}   {rate:8.1%}   {rate / fraction:25.2f}   {1 - rate:26.1%}")
