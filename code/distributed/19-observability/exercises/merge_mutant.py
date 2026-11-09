"""Exercise 4: two ways to combine the histograms of workers that ran different numbers of steps. The right one adds
the counts; the mutant averages each worker's fractions per bucket, as if every worker had counted as many values."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from telemetry import Histogram  # noqa: E402

BOUNDS = [100, 200, 300, 400, 600, 900]
fast, slow = Histogram(BOUNDS), Histogram(BOUNDS)
for _ in range(9900):
    fast.observe(150)
for _ in range(100):  # the slow worker ran fewer steps, because each took longer
    slow.observe(800)
merged = fast.merge(slow)
fractions = [(a / fast.n + b / slow.n) / 2 for a, b in zip(fast.counts, slow.counts, strict=True)]
print("merged counts:", merged.counts, f"p99 at most {merged.quantile(0.99)}, p99.5 at most {merged.quantile(0.995)}")
print("mutant fractions:", [round(f, 3) for f in fractions], "-> half the values above 600, by the mutant")
