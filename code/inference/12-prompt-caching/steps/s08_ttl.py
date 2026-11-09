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
print("trace  TTL (s)  tokens found  blocks held  GiB held, BASE  GiB held, 6.7B")
for name, trace in TRACES.items():
    for ttl in (5, 30, 60, 300, 3600):
        found, blocks = with_ttl(trace, ttl)
        gib = [blocks * b / 2**30 for b in PER_BLOCK.values()]
        print(f"{name:6} {ttl:8} {found:13.1%} {blocks:12,.0f} {gib[0]:15.2f} {gib[1]:15.0f}")
