"""Exercise 5: the burst of step 5 against pools of one, two and three encoder workers, with and without a
queue limit of 10 an encoder."""
import heapq
import runpy
from pathlib import Path

import numpy as np

st = runpy.run_path(str(Path(__file__).parents[1] / "steps" / "s05_pool.py"), run_name="exercise")
STEP, ENCODE = st["STEP"], st["ENCODE"]


def pool(images, workers, limit=None):
    free, busy, ttft = [0.0] * workers, [], []
    for a in images:
        busy = [d for d in busy if d > a]
        if limit is not None and len(busy) >= limit * workers:
            ttft.append(None)
            continue
        start = max(heapq.heappop(free), a)
        heapq.heappush(free, start + ENCODE)
        busy.append(start + ENCODE)
        ttft.append(((start + ENCODE) // STEP + 1) * STEP - a)
    return ttft


burst = st["arrivals"](4.0, 120, burst=(60, 80, 15.0))
for workers in (1, 2, 3):
    for limit in (None, 10):
        t = pool(burst, workers, limit)
        served = [x for x in t if x is not None]
        print(f"{workers} encoders, limit {limit}: refused {t.count(None):3}, TTFT p99"
              f" {np.percentile(served, 99):5.2f} s, max {max(served):5.2f} s")
