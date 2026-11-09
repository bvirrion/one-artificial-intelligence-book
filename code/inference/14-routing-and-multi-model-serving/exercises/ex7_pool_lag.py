"""Exercise 7: the smallest pool against the load time, for demand swinging every 10 and every 20 minutes."""
import math

from _sim import pool
from lab.servesim import fleet
from lab.trace import varying_trace

ns = pool()


def smallest(a, b, swap, start=12):
    both = sorted(a + b, key=lambda r: r.t)
    for n in range(start, 19):
        models = [k % 2 for k in range(n)]
        router = ns["Pool"](models)
        records = fleet(both, router, ns["GPU"], n, ns["SLOTS"], models=models, swap=swap)
        if max(ns["p99"]([r for r in records if r.tenant == m]) for m in (0, 1)) <= ns["TTFT_SLO"]:
            return n, router.swaps
    return None, None


print("period (s)   load (s)   workers   loads   (a static split needs 18)")
for period, swaps in ((600, (5, 10, 20, 30, 45)), (1200, (20, 45))):
    seconds = 2 * period
    a = varying_trace(lambda t, p=period: 40 * (1 + 0.8 * math.sin(2 * math.pi * t / p)), seconds, "chat", "chat",
                      seed=1, peak=72)
    b = varying_trace(lambda t, p=period: 40 * (1 - 0.8 * math.sin(2 * math.pi * t / p)), seconds, "chat", "chat",
                      seed=2, peak=72, tenant=1)
    for swap in swaps:
        n, loads = smallest(a, b, swap)
        print(f"{period:10} {swap:10} {n!s:>9} {loads!s:>7}")
