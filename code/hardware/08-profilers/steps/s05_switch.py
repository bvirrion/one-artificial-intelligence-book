"""The same sampler, with Python's thread switch interval cut from 5 ms to 0.1 ms so that the
sampling thread can interrupt Python code too. Two runs: their counts and a 95 % interval for
each share."""
import math
import sys

from s01_program import step
from sampler import Sampler

sys.setswitchinterval(1e-4)
for run in (1, 2):
    with Sampler(period=0.001, seed=run) as sampler:
        for _ in range(50):
            step()
    counts = sampler.flat()
    total = sum(counts.values())
    print(f"run {run}: {total} samples in the step")
    for name in ("product", "<genexpr>", "helper"):
        p = counts[name] / total
        half = 1.96 * math.sqrt(p * (1 - p) / total)  # a share's standard error: sqrt(p(1-p)/n)
        print(f"  {name:10s} {counts[name]:5d} samples {p:6.1%}  "
              f"[{p - half:6.1%}, {p + half:6.1%}]")
