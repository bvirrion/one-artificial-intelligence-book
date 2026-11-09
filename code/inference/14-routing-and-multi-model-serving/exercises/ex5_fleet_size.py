"""Exercise 5: the hit rate of three routers on fleets of 4 to 32 workers, the session rate scaled to the fleet."""
from _sim import routers
from lab.servesim import fleet
from lab.trace import chat_trace

ns = routers()


class Affinity:
    def __init__(self, n):
        self.ring = ns["Ring"](range(n))

    def route(self, req, workers, now):
        return self.ring.owner(f"session {req.session}")


print("workers   round robin   bounded 1.25   affinity   (hit rate in prompt tokens)")
for n in (4, 8, 16, 32):
    trace = chat_trace(120, 120 * n / 16, seed=1)
    hits = []
    for router in (ns["RoundRobin"](), ns["Bounded"](1.25), Affinity(n)):
        records = fleet(trace, router, ns["GPU"], n, 32, cache_blocks=ns["CACHE"])
        hits.append(sum(r.cached for r in records) / sum(r.prompt for r in records))
    print(f"{n:7} {hits[0]:13.1%} {hits[1]:14.1%} {hits[2]:10.1%}")
