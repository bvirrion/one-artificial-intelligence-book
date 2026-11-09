from collections import defaultdict

import numpy as np
from lab.servesim import Continuous, Cost, simulate
from lab.trace import poisson_trace

COST = Cost(t_a=1.391e-3, t_b=0.2018e-3, prefill_per_token=0.0743e-3)  # ch. 9's fit, fixed
W_IN, W_OUT = 1, 2  # a prompt token and an output token, weighed as Sheng et al. do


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
    """Per tenant: share of requests admitted, of tokens, and of weighted service, start to end."""
    got = defaultdict(lambda: [0, 0, 0])
    for r in records:
        admitted, written = start <= r.start < end, sum(start <= t < end for t in r.times)
        got[r.tenant][0] += admitted
        got[r.tenant][1] += r.prompt * admitted + written
        got[r.tenant][2] += W_IN * r.prompt * admitted + W_OUT * written
    total = [got[0][k] + got[1][k] for k in range(3)]
    for t in (0, 1):
        p90 = 1000 * np.percentile([r.first - r.arrival for r in records if r.tenant == t], 90)
        shares = " ".join(f"{got[t][k] / total[k]:8.0%}" for k in range(3))
        print(f"{name:11} {'AB'[t]} {shares}{p90:9.0f}")


one_out = COST.t_b + COST.t_a / 8  # one row's part of a decode step over 8 rows
print(f"the engine: a prompt token {1000 * COST.prefill_per_token:.3f} ms, an output token among 8 "
      f"{1000 * one_out:.3f} ms, {one_out / COST.prefill_per_token:.1f} times as much")
trace = two_tenants(60, 60)  # both ask for more than the engine can give
print("policy   tenant requests  tokens  weighted 1:2  TTFT p90 (ms)")
for policy in (Continuous(), RoundRobin()):
    table(type(policy).__name__, simulate(trace, policy, COST, slots=8))
