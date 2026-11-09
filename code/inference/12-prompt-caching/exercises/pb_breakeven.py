"""Weekend problem: a cache's break-even. From a generated trace, a write premium and a time to live to the reuses a
written block needs, the share of blocks that reach them, the hit rate in tokens at which caching starts to save, and
the bill on three traces. Exact."""
from collections import Counter

from _traces import BLOCK, agent, chat, leading, tokens

PRICES = ((1.25, 0.1, 300), (2.0, 0.1, 3600))  # write, read, TTL in seconds


def live_run(r, last, ttl):
    """The leading blocks of r's prompt still alive at r's arrival."""
    return leading(r.prefix, lambda h: h in last and r.t - last[h] <= ttl)


def lives(trace, ttl):
    """Each time a block is written: how many times it is found before it expires."""
    last, reuses, alive_since = {}, Counter(), {}
    for r in trace:
        run = live_run(r, last, ttl)
        for h in r.prefix[:run]:
            reuses[alive_since[h]] += 1
        for h in r.prefix[run:]:  # written again: a new life
            alive_since[h] = (h, r.t)
            reuses[alive_since[h]] += 0
        last.update((h, r.t) for h in r.prefix)
    return list(reuses.values())


def bill(trace, ttl, write, read):
    last, cost = {}, 0.0
    for r in trace:
        run = live_run(r, last, ttl)
        cost += BLOCK * (run * read + (len(r.prefix) - run) * write) + r.prompt % BLOCK
        last.update((h, r.t) for h in r.prefix)
    return cost / tokens(trace)


chat3 = chat()
for write, read, ttl in PRICES:
    k = (write - 1) / (1 - read)
    need, counts = int(k) + 1, lives(chat3, ttl)
    print(f"1-2. write {write}, read {read}, TTL {ttl} s: break-even {k:.2f} reuses, so {need}; "
          f"{sum(c >= need for c in counts) / len(counts):.1%} of {len(counts):,} writes reach it, "
          f"mean {sum(counts) / len(counts):.2f} reuses")
    print(f"3. caching saves when the hit rate in tokens passes (w - 1)/(w - r) = "
          f"{(write - 1) / (write - read):.1%}")
    for name, trace in (("chat", chat3), ("chat, 1 turn, 1 system", chat(turns=1.0, systems=1)),
                        ("agent", agent())):
        last, found = {}, 0
        for r in trace:
            found += live_run(r, last, ttl) * BLOCK
            last.update((h, r.t) for h in r.prefix)
        cost = bill(trace, ttl, write, read)
        print(f"4. {name:23} hit rate {found / tokens(trace):6.1%}  bill {cost:6.1%}")
