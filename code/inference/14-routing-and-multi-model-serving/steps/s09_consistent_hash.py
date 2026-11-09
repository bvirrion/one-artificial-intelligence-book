import bisect
import hashlib
import random

from lab.servesim import Cost, fleet, latency_report
from lab.trace import chat_trace, describe

# Chapter 13's 6.7B model at 16 bits, one A100 a worker, from the datasheet's constants.
GPU = Cost(t_a=13.4e9 / 2039e9, t_b=13.4e9 / 312e12, per_ctx=524_288 / 2039e9,
           prefill_per_token=13.4e9 / 156e12)
WORKERS, SLOTS, SECONDS = 16, 32, 120
CACHE = 4096  # blocks of 16 tokens each worker keeps: 34 GB of keys and values at 6.7B


class RoundRobin:
    """Worker 0, 1, 2, and so on in turn, whatever each one holds."""

    def __init__(self):
        self.turn = -1

    def route(self, req, workers, now):
        self.turn += 1
        return self.turn % len(workers)


TRACE = chat_trace(SECONDS, 120, seed=1)  # sessions; each turn resends the conversation


def run(router):
    return fleet(TRACE, router, GPU, WORKERS, SLOTS, cache_blocks=CACHE)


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


class CacheAware:
    """The worker whose cache holds the longest run of the prompt's leading blocks; among
    equals, the least loaded."""

    def route(self, req, workers, now):
        return max(range(len(workers)), key=lambda k: (workers[k].found(req),
                                                       -workers[k].load))


class Bounded:
    """Cache-aware among the workers holding at most slack times the mean load, plus one."""

    def __init__(self, slack):
        self.slack = slack

    def route(self, req, workers, now):
        bound = self.slack * sum(w.load for w in workers) / len(workers) + 1
        allowed = [k for k in range(len(workers)) if workers[k].load <= bound]
        return max(allowed, key=lambda k: (workers[k].found(req), -workers[k].load))


def point(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


class Ring:
    """Consistent hashing: each worker at `copies` points of a circle of 64-bit hashes; a key
    belongs to the first worker point at or after the key's own point, going round."""

    def __init__(self, workers, copies=100):
        self.points = sorted((point(f"worker {w} copy {c}"), w)
                             for w in workers for c in range(copies))

    def owner(self, key):
        i = bisect.bisect_left(self.points, (point(key), -1))
        return self.points[i % len(self.points)][1]


class Affinity:
    """Every turn of a session to the worker the ring gives the session."""

    def __init__(self):
        self.ring = Ring(range(WORKERS))

    def route(self, req, workers, now):
        return self.ring.owner(f"session {req.session}")


def table(routers):
    print("router                    hit rate   TTFT p50      p99   busiest worker")
    for name, make in routers.items():
        records = run(make())
        hit = sum(r.cached for r in records) / sum(r.prompt for r in records)
        ttft = latency_report(records)["ttft"]
        busiest = max(sum(r.worker == k for r in records) for k in range(WORKERS))
        print(f"{name:24} {hit:8.1%} {ttft[50]:10.3f} {ttft[99]:8.3f}"
              f" {busiest * WORKERS / len(records):8.2f} x mean")


d = describe(TRACE)
print(f"{d['count']} requests, {d['rate']:.0f} a second, {d['sessions']} sessions; an endless"
      f" cache would hold {d['block_hit']:.0%} of their full blocks")
table({"round robin": RoundRobin, "bounded, 1.25 x mean": lambda: Bounded(1.25),
       "session affinity": Affinity})
keys = [f"session {s}" for s in range(100_000)]
ring, smaller = Ring(range(16)), Ring([w for w in range(16) if w != 7])
moved = {"modulo 16 to modulo 15": sum(point(k) % 16 != point(k) % 15 for k in keys),
         "ring of 16 to ring of 15": sum(ring.owner(k) != smaller.owner(k) for k in keys)}
for name, n in moved.items():
    print(f"worker 7 leaves, {name}: {n:,} of {len(keys):,} sessions move"
          f" ({n / len(keys):.1%})")
