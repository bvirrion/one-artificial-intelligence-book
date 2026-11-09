"""Exercise 10.7: LRU with the prompt's head touched last (chapter 10) or first, and first-in first-out eviction."""
from collections import OrderedDict

from lab.trace import chat_trace

trace = chat_trace(seconds=1800, rate=2.0, block=2048)


def hit_rate(capacity, policy):
    cache, hits, total = OrderedDict(), 0, 0
    for r in trace:
        run = 0
        while run < len(r.prefix) and r.prefix[run] in cache:
            run += 1
        hits, total = hits + run, total + len(r.prefix)
        for h in (r.prefix if policy == "LRU, head first" else reversed(r.prefix)):
            if policy == "FIFO" and h in cache:
                continue  # first in, first out: a hit does not make a block younger
            cache.pop(h, None)
            cache[h] = True
        while len(cache) > capacity:
            cache.popitem(last=False)
    return hits / total


for capacity in (64, 256, 1024, 4096):
    print(f"{capacity:5} blocks: " + ", ".join(f"{p} {hit_rate(capacity, p):.1%}"
                                              for p in ("LRU, head last", "LRU, head first", "FIFO")))
