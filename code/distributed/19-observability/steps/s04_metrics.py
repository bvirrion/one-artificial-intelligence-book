"""A counter, a gauge and a histogram, fed with the backward times of one rank."""
import math
import random

from telemetry import Counter, Gauge, Histogram

BOUNDS = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 100]  # milliseconds
rng = random.Random(0)
steps, last, hist = Counter(), Gauge(), Histogram(BOUNDS)
times = [rng.lognormvariate(1.5, 0.2) * (8 if rng.random() < 0.01 else 1) for _ in range(10_000)]
for t in times:
    steps.add()
    last.set(t)
    hist.observe(t)
exact = sorted(times)
print(f"counter {steps.value}, gauge {last.value:.2f} ms (the last value only)")
print("buckets:", dict(zip([*BOUNDS, "inf"], hist.counts, strict=True)))
for q in (0.5, 0.99, 0.999):
    value = exact[math.ceil(q * len(exact)) - 1]  # the value of rank ceil(q n), as Histogram.quantile counts
    print(f"p{q * 100:g}: the histogram says at most {hist.quantile(q)} ms; the exact value is {value:.2f}")
