"""Rank 2's link to rank 0 sometimes takes 200 ms longer: the median step hardly moves, the tail does."""
import numpy as np
from faulty import run

for p in (0.0, 0.01, 0.05):
    logs, _ = run(29792, flaky=(2, p))
    steps = np.add(logs[0]["compute"], logs[0]["wait"]) * 1000
    p50, p99 = np.percentile(steps, [50, 99])
    print(f"p {p:4.2f}  median {p50:5.1f} ms  p99 {p99:5.1f} ms  max {steps.max():5.1f} ms  "
          f"run {steps.sum() / 1000:5.2f} s")
