from collections import OrderedDict

from lab.trace import chat_trace, describe

trace = chat_trace(seconds=1800, rate=2.0, block=2048)  # generated: 3 system prompts, multi-turn sessions
d = describe(trace)
print(f"{d['count']} requests in {d['sessions']} sessions over {d['span'] / 60:.0f} min; "
      f"{sum(len(r.prefix) for r in trace):,} prompt blocks of 16 tokens")


def hit_rate(capacity):
    """Prompt blocks found in an LRU cache of capacity unreferenced blocks, requests taken one at a time."""
    cache, hits, total = OrderedDict(), 0, 0
    for r in trace:
        run = 0
        while run < len(r.prefix) and r.prefix[run] in cache:  # a block counts only after every block before it
            run += 1
        hits, total = hits + run, total + len(r.prefix)
        for h in reversed(r.prefix):  # the prompt's head touched last, so it is evicted last
            cache.pop(h, None)
            cache[h] = True
        while len(cache) > capacity:
            cache.popitem(last=False)  # the least recently used
    return hits / total


print(f"an unlimited cache would find {d['block_hit']:.1%} of them")
print("pool (blocks)   MiB at BASE's shape   hit rate")
for capacity in (64, 256, 1024, 4096, 16384):
    print(f"{capacity:13,} {capacity * 16 * 4096 / 2**20:21.0f} {hit_rate(capacity):10.1%}")
