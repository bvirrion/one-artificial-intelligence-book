"""The weekend problem: the bookkeeping's share of the step, three ways. The stopwatch (s01);
our sampler, with a 95 % interval; and cProfile, corrected by subtracting a cost per call
calibrated on another function, 100,000 calls of an empty one."""
import cProfile
import math
import sys

import common  # noqa: F401
from s01_program import CALLS, bookkeeping, clocked, product, step
from sampler import Sampler

hot, cold = clocked(product), clocked(bookkeeping)
print(f"stopwatch: bookkeeping {cold / (hot + cold):5.1%}")

sys.setswitchinterval(1e-4)
with Sampler(period=0.001) as sampler:
    for _ in range(50):
        step()
sys.setswitchinterval(5e-3)
counts = sampler.flat()
n = sum(counts.values())
p = 1 - counts["product"] / n
half = 1.96 * math.sqrt(p * (1 - p) / n)
print(f"sampler: bookkeeping {p:5.1%} [{p - half:5.1%}, {p + half:5.1%}] from {n} samples")

profiler = cProfile.Profile()


def traced(fn):
    def run():
        profiler.enable()
        fn()
        profiler.disable()
    return run


def empty():
    pass


def calibration():
    for _ in range(100_000):
        empty()


per_call = (clocked(traced(calibration)) - clocked(calibration)) / 100_000
hot_p, cold_p = clocked(traced(product)), clocked(traced(bookkeeping))
fixed = cold_p - (2 * CALLS + 1) * per_call
print(f"cProfile raw: bookkeeping {cold_p / (hot_p + cold_p):5.1%}; "
      f"calibrated cost {per_call * 1e9:.0f} ns a call")
print(f"cProfile corrected: bookkeeping {fixed / (hot_p + fixed):5.1%}")
