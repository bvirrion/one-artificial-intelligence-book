"""Exercise 2: 200 steps of SMALL: median, mean, minimum and maximum, and the slowest five."""
from common import make_step
from lab.base_model import SMALL
from lab.timing import measure

_, step, _, _ = make_step(SMALL, 16, 64)
t = measure(step, repeat=200, warmup=5)
ms = sorted(v * 1e3 for v in t.times)
print(f"median {t.median * 1e3:.1f} ms, mean {t.mean * 1e3:.1f} ms, min {ms[0]:.1f} ms, max {ms[-1]:.1f} ms")
print("slowest five:", ", ".join(f"{v:.1f}" for v in ms[-5:]), "ms")
print(f"steps above 1.5 x the median: {sum(v > 1.5 * t.median * 1e3 for v in ms)} of {len(ms)}")
