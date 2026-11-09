"""Exercise 6: step 11's hedged requests, the copy sent after each percentile of the unhedged run."""
import runpy
from pathlib import Path

import numpy as np

s11 = runpy.run_path(str(Path(__file__).parents[1] / "steps" / "s11_hedge.py"), run_name="exercise")
plain, _ = s11["simulate"]()
print(f"no hedging: p99 {np.percentile(plain, 99):.0f} ms")
for q in (50, 75, 90, 95, 98, 99):
    after = np.percentile(plain, q)
    lat, work = s11["simulate"](hedge=after / 1000)
    print(f"a copy after p{q} = {after:4.0f} ms: p50 {np.median(lat):6.0f} ms, p99 {np.percentile(lat, 99):6.0f} ms, "
          f"copies {work[1] / work[0]:5.1%} of the work")
