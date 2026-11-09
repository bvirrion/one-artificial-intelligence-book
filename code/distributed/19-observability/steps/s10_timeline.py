"""The four ranks' spans on one time line, for one step: when each rank started and finished its all-reduce, and who
waited for whom. The first rank to start waits longest; the last to start is the one the others waited for."""
from ranks import run

STEP = 100


def finish(rank, group, tracer):
    return [e for e in tracer.events if e["args"]["step"] == STEP]


spans = run(29940, steps=STEP + 1, finish=finish)
zero = min(e["ts"] for events in spans.values() for e in events)
print(f"step {STEP}, in ms from the first span on any rank")
for rank in sorted(spans):
    line = "  ".join(f"{e['name']} {(e['ts'] - zero) / 1000:5.1f}-{(e['ts'] + e['dur'] - zero) / 1000:5.1f}"
                     for e in spans[rank] if e["name"] in ("backward", "all-reduce"))
    print(f"rank {rank}  {line}")
start = {r: next(e["ts"] for e in spans[r] if e["name"] == "all-reduce") for r in spans}
print("the last rank into the all-reduce:", max(start, key=start.get))
