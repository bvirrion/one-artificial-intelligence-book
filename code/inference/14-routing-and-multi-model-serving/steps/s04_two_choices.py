import random

from lab.servesim import Cost, fleet, latency_report
from lab.trace import poisson_trace

# Chapter 13's 6.7B model at 16 bits, one A100 a worker, from the datasheet's constants.
GPU = Cost(t_a=13.4e9 / 2039e9, t_b=13.4e9 / 312e12, per_ctx=524_288 / 2039e9,
           prefill_per_token=13.4e9 / 156e12)
WORKERS, SLOTS, SECONDS = 16, 32, 60
RATES = (90, 115, 130, 140)  # requests a second, to the whole fleet


class RoundRobin:
    """Worker 0, 1, 2, and so on in turn, whatever each one holds."""

    def __init__(self):
        self.turn = -1

    def route(self, req, workers, now):
        self.turn += 1
        return self.turn % len(workers)


def run(router, rate, seed=1):
    """A minute of generated chat requests through the fleet: one Record per request."""
    trace = poisson_trace(rate, SECONDS, "chat", "chat", seed=seed)
    return fleet(trace, router, GPU, WORKERS, SLOTS)


class LeastLoaded:
    """The worker holding the fewest requests, by the loads it last read; it reads them again
    when they are period seconds old (0: before every request)."""

    def __init__(self, period=0.0):
        self.period, self.read_at, self.loads = period, 0.0, None

    def seen(self, workers, now):
        if self.loads is None or now - self.read_at >= self.period:
            self.loads, self.read_at = [w.load for w in workers], now
        return self.loads

    def route(self, req, workers, now):
        loads = self.seen(workers, now)
        return loads.index(min(loads))


class TwoChoices(LeastLoaded):
    """Two workers at random; the less loaded of the two, by the same loads."""

    def __init__(self, period=0.0, seed=1):
        super().__init__(period)
        self.rng = random.Random(seed)

    def route(self, req, workers, now):
        loads = self.seen(workers, now)
        a, b = self.rng.sample(range(len(loads)), 2)
        return a if loads[a] <= loads[b] else b


ROUTERS = {"round robin": RoundRobin, "least loaded, 0.5 s": lambda: LeastLoaded(0.5),
           "two choices, 0.5 s": lambda: TwoChoices(0.5)}
print(f"{WORKERS} workers of {SLOTS} slots      time to first token (s)")
print("router                  rate     p50     p99")
for name, make in ROUTERS.items():
    for rate in RATES:
        ttft = latency_report(run(make(), rate))["ttft"]
        print(f"{name:22} {rate:5} {ttft[50]:7.3f} {ttft[99]:7.3f}")
records = run(TwoChoices(0.5), 130)
windows = {}  # each half second of arrivals: how many went to each worker
for r in records:
    counts = windows.setdefault(int(r.arrival / 0.5), [0] * WORKERS)
    counts[r.worker] += 1
share = sum(max(c) / sum(c) for c in windows.values()) / len(windows)
print(f"at 130 a second, one worker took {share:.0%} of each half second's requests")
