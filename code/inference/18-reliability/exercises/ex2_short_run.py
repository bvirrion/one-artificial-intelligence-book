"""Exercise 2: the run of step 1 under ten seeds. Each run is ten minutes; the objective allows 1 miss in 1,000."""
import numpy as np
from lab.servesim import Continuous, Cost, simulate
from lab.trace import chat_trace

for seed in range(18, 28):
    trace = chat_trace(600.0, 4.0, seed=seed)
    records = simulate(trace, Continuous(), Cost(0.003, 0.0003, prefill_per_token=0.00002), slots=8)
    ttft = np.array([r.first - r.arrival for r in records])
    bad = int((ttft > 0.5).sum())
    print(f"seed {seed}: {len(records):5} requests, {bad:3} missed, indicator {1 - bad / len(records):.3%}, "
          f"burn rate {bad / len(records) / 0.001:5.2f}")
