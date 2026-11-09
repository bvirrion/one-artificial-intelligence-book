from lab.trace import BLOCK, agent_trace, chat_trace

PER_BLOCK = {"BASE": BLOCK * 4096, "6.7B, 16-bit": BLOCK * 524_288}  # bytes of keys and values


def with_ttl(trace, ttl):
    """Each block kept until ttl seconds after its last use: the share of prompt tokens found,
    and the mean number of blocks held."""
    last, found, held = {}, 0, 0.0
    for r in trace:
        alive = [h in last and r.t - last[h] <= ttl for h in r.prefix]
        found += (alive + [False]).index(False) * BLOCK  # the leading run of live blocks
        for h in r.prefix:
            held += min(r.t - last[h], ttl) if h in last else 0.0
            last[h] = r.t
    held += sum(min(ttl, trace[-1].t - t) for t in last.values())
    return found / sum(r.prompt for r in trace), held / (trace[-1].t - trace[0].t)


TRACES = {"chat": chat_trace(1800, 2.0, block=2048),  # the traces of the previous listing
          "agent": agent_trace(1800, 120, block=2048)}
def bill(trace, ttl, write, read):
    """The input bill with caching over the bill without: a token found costs read, a token
    of a full block not found is written at write, the rest of the prompt costs 1."""
    last, cost = {}, 0.0
    for r in trace:
        alive = [h in last and r.t - last[h] <= ttl for h in r.prefix]
        run = (alive + [False]).index(False)
        cost += BLOCK * (run * read + (len(r.prefix) - run) * write) + r.prompt % BLOCK
        last.update((h, r.t) for h in r.prefix)  # a read refreshes the time to live
    return cost / sum(r.prompt for r in trace)


PRICES = [(1.25, 0.1, 300), (2.0, 0.1, 3600), (1.25, 0.05, 300), (2.5, 0.1, 3600)]
print("write  read  TTL (s)  break-even reuses  bill, chat  bill, agent")
for write, read, ttl in PRICES:  # as multiples of the price of an uncached input token
    bills = [bill(trace, ttl, write, read) for trace in TRACES.values()]
    print(f"{write:5.2f} {read:5.2f} {ttl:8} {(write - 1) / (1 - read):18.2f} "
          f"{bills[0]:11.1%} {bills[1]:12.1%}")
