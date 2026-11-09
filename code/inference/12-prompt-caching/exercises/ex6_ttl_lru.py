"""Exercise 6: a time to live against a fixed size. On s05's chat trace, each TTL's mean and peak number of blocks held,
and an LRU cache (the head of each prompt touched last) given the TTL's mean, then its peak, as its size."""
import heapq
from collections import OrderedDict

from _traces import BLOCK, chat, leading, tokens

trace = chat()


def ttl_cache(ttl):
    last, found, expiry, peak, held = {}, 0, [], 0, set()
    area = 0.0
    for r in trace:
        while expiry and expiry[0][0] < r.t:  # drop the blocks whose time ran out
            t, h = heapq.heappop(expiry)
            if last.get(h, -1) + ttl == t:
                held.discard(h)
        found += leading(r.prefix, held.__contains__) * BLOCK
        for h in r.prefix:
            area += min(r.t - last[h], ttl) if h in last else 0.0
            last[h] = r.t
            held.add(h)
            heapq.heappush(expiry, (r.t + ttl, h))
        peak = max(peak, len(held))
    area += sum(min(ttl, trace[-1].t - t) for t in last.values())
    return found / tokens(trace), area / (trace[-1].t - trace[0].t), peak


def lru(capacity):
    cache, found = OrderedDict(), 0
    for r in trace:
        found += leading(r.prefix, cache.__contains__) * BLOCK
        for h in reversed(r.prefix):
            cache.pop(h, None)
            cache[h] = True
        while len(cache) > capacity:
            cache.popitem(last=False)
    return found / tokens(trace)


print("TTL (s)  found  mean blocks  peak blocks  LRU of the mean  LRU of the peak")
for ttl in (5, 30, 60, 300):
    found, mean, peak = ttl_cache(ttl)
    print(f"{ttl:7} {found:6.1%} {mean:12,.0f} {peak:12,} {lru(round(mean)):16.1%} {lru(peak):16.1%}")
