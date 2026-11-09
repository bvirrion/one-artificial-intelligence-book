import math

import numpy as np
from lab.servesim import Cost, fleet
from lab.trace import varying_trace

GPU = Cost(t_a=13.4e9 / 2039e9, t_b=13.4e9 / 312e12, per_ctx=524_288 / 2039e9,
           prefill_per_token=13.4e9 / 156e12)
SLOTS, SECONDS, TTFT_SLO = 32, 1200, 0.450


def demand(phase):  # requests a second: 8 to 72 and back every ten minutes
    return lambda t: 40 * (1 + 0.8 * math.sin(2 * math.pi * t / 600 + phase))


A = varying_trace(demand(0.0), SECONDS, "chat", "chat", seed=1, peak=72)
B = varying_trace(demand(math.pi), SECONDS, "chat", "chat", seed=2, peak=72, tenant=1)


class LeastLoaded:
    def route(self, req, workers, now):
        loads = [w.load for w in workers]
        return loads.index(min(loads))


class Pool:
    """Least loaded among the workers holding the request's model. When even that one is full,
    the least loaded worker of the other model takes no more requests; once empty, it loads
    this model and takes the next request."""

    def __init__(self, models):
        self.holds, self.draining, self.swaps = list(models), {}, 0

    def route(self, req, workers, now):
        m = req.tenant
        for k, target in list(self.draining.items()):
            if target == m and workers[k].load == 0:
                del self.draining[k]
                self.holds[k], self.swaps = m, self.swaps + 1
                return k
        mine = [k for k, h in enumerate(self.holds) if h == m and k not in self.draining]
        best = min(mine, key=lambda k: workers[k].load)
        if workers[best].load >= SLOTS and m not in self.draining.values():
            others = [k for k, h in enumerate(self.holds) if h != m and k not in self.draining]
            if len(others) > 1:
                self.draining[min(others, key=lambda k: workers[k].load)] = m
        return best


def p99(records):
    return np.percentile([r.first - r.arrival for r in records], 99)


def static(trace):
    """The fewest workers that keep one model's p99 TTFT within the limit, alone."""
    return next(n for n in range(4, 40)
                if p99(fleet(trace, LeastLoaded(), GPU, n, SLOTS)) <= TTFT_SLO)


def pooled(swap, start):
    """The fewest workers a pool needs for both models, each loading in swap seconds."""
    both = sorted(A + B, key=lambda r: r.t)
    for n in range(start, 40):
        models = [k % 2 for k in range(n)]
        router = Pool(models)
        records = fleet(both, router, GPU, n, SLOTS, models=models, swap=swap)
        if max(p99([r for r in records if r.tenant == m]) for m in (0, 1)) <= TTFT_SLO:
            return n, router.swaps


print(f"two models, {len(A) + len(B)} requests in {SECONDS} s; p99 TTFT within {TTFT_SLO} s")
a, b = static(A), static(B)
print(f"static split: {a} + {b} = {a + b} workers")
for swap, start in ((10, 12), (60, 14)):
    n, swaps = pooled(swap, start)
    print(f"one pool, a model loads in {swap:3} s: {n} workers, {swaps} loads")
