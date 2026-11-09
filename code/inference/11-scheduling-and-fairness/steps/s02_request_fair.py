from collections import defaultdict

import numpy as np
from lab.servesim import Continuous, Cost, simulate
from lab.trace import poisson_trace

COST = Cost(t_a=1.391e-3, t_b=0.2018e-3, prefill_per_token=0.0743e-3)  # ch. 9's fit, fixed


def two_tenants(rate_a, rate_b, seconds=20.0, seed=1):
    a = poisson_trace(rate_a, seconds, prompt=96, output=(8, 16), seed=seed, block=128, tenant=0)
    b = poisson_trace(rate_b, seconds, prompt=(8, 24), output=(8, 24), seed=seed + 100, block=128,
                      tenant=1)
    return sorted(a + b, key=lambda r: r.t)


class RoundRobin(Continuous):
    """Fair in requests: the tenants with a request waiting take turns, one request each."""

    def __init__(self):
        self.last = -1

    def choose(self, waiting, trace, now):
        tenants = sorted({trace[i].tenant for i in waiting})
        turn = next((t for t in tenants if t > self.last), tenants[0])
        self.last = turn
        return next(k for k, i in enumerate(waiting) if trace[i].tenant == turn)


def table(name, records, start=2.0, end=18.0):
    """Per tenant: share of requests admitted and of tokens processed, start to end, and TTFT."""
    got = defaultdict(lambda: [0, 0])
    for r in records:
        admitted = start <= r.start < end
        got[r.tenant][0] += admitted
        got[r.tenant][1] += r.prompt * admitted + sum(start <= t < end for t in r.times)
    n, tokens = got[0][0] + got[1][0], got[0][1] + got[1][1]
    for t in (0, 1):
        ttft = [r.first - r.arrival for r in records if r.tenant == t]
        p50, p90 = 1000 * np.percentile(ttft, (50, 90))
        shares = f"{got[t][0] / n:9.0%} {got[t][1] / tokens:7.0%}"
        print(f"{name:11} {'AB'[t]} {shares} {p50:9.0f} {p90:9.0f}")


trace = two_tenants(60, 60)  # both ask for more than the engine can give
print("policy   tenant requests tokens  TTFT p50 (ms)  p90")
for policy in (Continuous(), RoundRobin()):
    table(type(policy).__name__, simulate(trace, policy, COST, slots=8))
