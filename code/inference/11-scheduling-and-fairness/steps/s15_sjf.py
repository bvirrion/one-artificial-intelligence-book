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


class SJF(Continuous):
    """Shortest job first: admit the request whose output is predicted shortest. The prediction is
    off by a factor exp(N(0, sigma)): sigma 0 is an oracle that knows every output length."""

    def __init__(self, sigma, seed=3):
        self.sigma, self.rng, self.guess = sigma, np.random.default_rng(seed), {}

    def arrive(self, waiting, trace, i):
        self.guess[i] = trace[i].output * np.exp(self.sigma * self.rng.standard_normal())

    def choose(self, waiting, trace, now):
        return min(range(len(waiting)), key=lambda k: (self.guess[waiting[k]], k))


trace = poisson_trace(40, 30.0, prompt=(8, 24), output=(8, 104), seed=4, block=128)  # one tenant
print("policy      end-to-end p50, p99 (ms)   longest wait (ms)   wait p90 of outputs over 90 (ms)")
for name, policy in (("first come", Continuous()), ("SJF oracle", SJF(0.0)),
                     ("SJF s=0.5", SJF(0.5)), ("SJF s=1", SJF(1.0)), ("SJF s=2", SJF(2.0))):
    records = simulate(trace, policy, COST, slots=8)
    e2e = 1000 * np.percentile([r.done - r.arrival for r in records], (50, 99))
    wait = [1000 * (r.start - r.arrival) for r in records]
    long = np.percentile([w for w, r in zip(wait, records, strict=True) if r.output > 90], 90)
    print(f"{name:10} {e2e[0]:10.0f} {e2e[1]:8.0f} {max(wait):18.0f} {long:22.0f}")
