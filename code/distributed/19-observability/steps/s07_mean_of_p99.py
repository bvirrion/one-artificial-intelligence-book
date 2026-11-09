"""Simulated: 1,000 workers, 600 steps each. The 20 workers of one rack are slow on every step. The fleet's p99 three
ways: the mean of the workers' p99s, the p99 of all the values pooled, and the p99 of the merged histograms."""
import numpy as np
from telemetry import Histogram

rng = np.random.default_rng(1)
WORKERS, STEPS, BOUNDS = 1000, 600, [150, 175, 200, 225, 250, 275, 300, 350, 400, 500, 700, 900, 1200]
times = rng.normal(210, 30, (WORKERS, STEPS)).clip(150)
times[600:620] = 900 + rng.normal(0, 10, (20, STEPS))  # one rack: workers 600 to 619

per_worker = np.percentile(times, 99, axis=1)
print(f"mean of the workers' p99s   {per_worker.mean():6.1f} ms")
print(f"p99 of all values pooled    {np.percentile(times, 99):6.1f} ms")
merged = Histogram(BOUNDS)
for w in range(WORKERS):
    h = Histogram(BOUNDS)
    for t in times[w]:
        h.observe(t)
    merged = merged.merge(h)
print(f"p99 of the merged histogram at most {merged.quantile(0.99)} ms; p95 at most {merged.quantile(0.95)} ms")
