"""Exercise 8: the same LRU cache on a scan that goes forwards one epoch and backwards the next."""
from collections import OrderedDict

ITEMS, EPOCHS = 7_521, 5


def lru_hits(size, order_of_epoch):
    """Hits over epochs 2 to EPOCHS of an LRU cache of `size` items, epoch e reading order_of_epoch(e)."""
    cache, hits = OrderedDict(), 0
    for epoch in range(EPOCHS):
        for key in order_of_epoch(epoch):
            if key in cache:
                cache.move_to_end(key)
                hits += epoch > 0
            else:
                cache[key] = None
                if len(cache) > size:
                    cache.popitem(last=False)
    return hits / (ITEMS * (EPOCHS - 1))


def same(epoch):
    return range(ITEMS)


def zigzag(epoch):
    return range(ITEMS) if epoch % 2 == 0 else range(ITEMS - 1, -1, -1)


print("cache, % of the data   same order   zigzag   cache fraction")
for fraction in (0.1, 0.5, 0.9):
    size = int(fraction * ITEMS)
    print(f"{fraction:20.0%}   {lru_hits(size, same):10.1%}   {lru_hits(size, zigzag):6.1%}   {size / ITEMS:14.1%}")
