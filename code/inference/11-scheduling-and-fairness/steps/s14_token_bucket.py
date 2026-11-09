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


class VTC(Continuous):
    """Sheng et al.'s virtual token counter: whoever got the fewest weighted tokens goes next."""

    def __init__(self, lift=True):
        self.counter, self.lift, self.last_left = defaultdict(float), lift, None

    def arrive(self, waiting, trace, i):
        u, queued = trace[i].tenant, {trace[j].tenant for j in waiting}
        if self.lift and u not in queued:  # back from idle: idle time is no credit
            others = [self.counter[t] for t in queued] or [self.counter[self.last_left]]
            self.counter[u] = max(self.counter[u], min(others))

    def choose(self, waiting, trace, now):
        k = min(range(len(waiting)), key=lambda k: (self.counter[trace[waiting[k]].tenant], k))
        if sum(trace[j].tenant == trace[waiting[k]].tenant for j in waiting) == 1:
            self.last_left = trace[waiting[k]].tenant
        return k

    def charge(self, tenant, prompt, output):
        self.counter[tenant] += W_IN * prompt + W_OUT * output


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


class Bucket:
    """A token bucket: it refills at rate tokens a second, up to size; a request takes its own."""

    def __init__(self, rate, size):
        self.rate, self.size, self.level, self.t = rate, size, size, 0.0

    def take(self, t, n):
        """None if n tokens are there at time t, else the reason for refusing."""
        self.level, self.t = min(self.size, self.level + self.rate * (t - self.t)), t
        if n > self.level:
            wait = 1000 * (n - self.level) / self.rate
            return f"429: over {self.rate:g} tokens/s; retry in {wait:.0f} ms"
        self.level -= n
        return None


trace = two_tenants(60, 20)  # s01's trace: A asks for 6,590 tokens a second, B for 675
print("limit per tenant  refused A, B   B's TTFT p50, p90, p99 (ms)   the first refusal")
for rate in (None, 6000, 4000, 2000):
    buckets = {0: Bucket(rate, rate), 1: Bucket(rate, rate)} if rate else {}
    kept, refused = [], {0: [], 1: []}
    for r in trace:
        reason = buckets[r.tenant].take(r.t, r.prompt + r.output) if rate else None
        refused[r.tenant].append(reason) if reason else kept.append(r)
    records = simulate(kept, Continuous(), COST, slots=8)
    b = 1000 * np.percentile([r.first - r.arrival for r in records if r.tenant == 1], (50, 90, 99))
    first = refused[0][0] if refused[0] else ""
    times = " ".join(f"{x:8.0f}" for x in b)
    row = f"{rate or 'none':>16} {len(refused[0]):6} {len(refused[1]):3} {times}"
    print(f"{row}   {first}".rstrip())
