"""Exercise 8: a request through six stages in sequence. The p99 of their sum against
the sum of their p99s, and against the 100 ms budget of s04."""
import numpy as np

rng = np.random.default_rng(0)
N = 1_000_000
STAGES = {"network in": 2, "features": 6, "candidates": 12, "ranker": 18,
          "filters": 2, "network out": 2}  # median ms
times = {k: m * rng.lognormal(0, 0.4, N) for k, m in STAGES.items()}
total = sum(times.values())
p99s = {k: np.quantile(v, 0.99) for k, v in times.items()}
print("stage p99s, ms: " + ", ".join(f"{k} {v:.1f}" for k, v in p99s.items()))
print(f"sum of stage p99s {sum(p99s.values()):.1f} ms; p99 of the sum "
      f"{np.quantile(total, 0.99):.1f} ms; p50 of the sum {np.median(total):.1f} ms")
print(f"requests over 100 ms: {np.mean(total > 100):.5f}")
