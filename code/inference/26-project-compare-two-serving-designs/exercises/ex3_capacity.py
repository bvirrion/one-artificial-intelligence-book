"""Exercise 3: how big each engine's prefix cache must be for each design's share of hits, with
the least recently used block dropped first, against the endless caches of s02."""
from collections import OrderedDict

from common import step

T = step("s02_trace")
trace, where = T["TRACE"], T["assign"](T["TRACE"])
for name in "AB":
    distinct = [len({h for r, k in zip(trace, where[name], strict=True) if k == e for h in r.prefix})
                for e in (0, 1)]
    row = []
    for blocks in (128, 256, 512, 1024, 2048):
        caches, hits, total = [OrderedDict(), OrderedDict()], 0, 0
        for r, k in zip(trace, where[name], strict=True):
            cache = caches[k]
            hits += sum(h in cache for h in r.prefix)
            total += len(r.prefix)
            for h in r.prefix:
                cache[h] = True
                cache.move_to_end(h)
            while len(cache) > blocks:
                cache.popitem(last=False)
        row.append(f"{blocks}: {hits / total:.0%}")
    print(f"design {name}: distinct blocks per engine {distinct[0]:,} and {distinct[1]:,}; "
          f"hits with caches of " + ", ".join(row))
