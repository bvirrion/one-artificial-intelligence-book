"""The step under our sampler, one sample a millisecond for 50 steps: the samples per innermost
function, as shares, against the shares s01 measured with the stopwatch."""
import sys

from s01_program import step
from sampler import Sampler

with Sampler(period=0.001) as sampler:
    for _ in range(50):
        step()
counts = sampler.flat()
total = sum(counts.values())
interval = sys.getswitchinterval()
print(f"{total} samples in the step; thread switch interval {interval * 1e3:.0f} ms")
for name in ("product", "<genexpr>", "helper"):  # a fixed list: rows must not depend on the run
    print(f"{name:12s} {counts[name]:5d} samples {counts[name] / total:6.1%}")
