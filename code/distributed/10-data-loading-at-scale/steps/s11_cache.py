from collections import OrderedDict

import numpy as np

ITEMS, EPOCHS = 7_521, 5  # the windows of s01, read for five epochs


class LRU:
    """A cache of `size` items that evicts the least recently used one, like an operating system's page cache."""

    def __init__(self, size):
        self.size, self.items = size, OrderedDict()

    def get(self, key):
        if key in self.items:
            self.items.move_to_end(key)
            return True
        self.items[key] = None
        if len(self.items) > self.size:
            self.items.popitem(last=False)
        return False


class Pinned:
    """A cache that keeps the first `size` items it sees and never evicts them."""

    def __init__(self, size):
        self.size, self.items = size, set()

    def get(self, key):
        if key in self.items:
            return True
        if len(self.items) < self.size:
            self.items.add(key)
        return False


def hit_rate(cache, shuffled, seed=0):
    """Hits over epochs 2 to EPOCHS (the first only fills the cache); the same order every epoch, or a new one."""
    rng, order, hits = np.random.default_rng(seed), np.arange(ITEMS), 0
    for epoch in range(EPOCHS):
        if shuffled:
            order = rng.permutation(ITEMS)
        now = sum(cache.get(int(k)) for k in order)
        hits += now if epoch else 0
    return hits / (ITEMS * (EPOCHS - 1))


print("cache, % of the data   LRU, same order   LRU, shuffled   pinned, same order   pinned, shuffled")
for fraction in (0.5, 0.9, 1.1):
    size = int(fraction * ITEMS)
    cells = [hit_rate(kind(size), shuffled) for kind in (LRU, Pinned) for shuffled in (False, True)]
    print(f"{fraction:20.0%}   " + "   ".join(f"{c:{w}.1%}" for c, w in zip(cells, (15, 13, 18, 16), strict=True)))
