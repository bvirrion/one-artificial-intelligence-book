"""Problem: the error budget of step 11's fleet. A request is good when its whole answer comes within 800 ms; the
objective is 99.9 %. Parts I-IV print what the solution uses."""
import runpy
from pathlib import Path

import numpy as np

s11 = runpy.run_path(str(Path(__file__).parents[1] / "steps" / "s11_hedge.py"), run_name="exercise")
TARGET, OBJECTIVE = 800.0, 0.999
plain, work = s11["simulate"]()
miss = (plain > TARGET).mean()
print(f"Part I: no hedging, {miss:.2%} miss; burn rate {miss / (1 - OBJECTIVE):.1f}; "
      f"slot-seconds of work {work[0]:,.0f}")
print("Part II: hedging after each percentile of the unhedged run")
for q in (90, 95, 97, 98):
    lat, w = s11["simulate"](hedge=np.percentile(plain, q) / 1000)
    m = (lat > TARGET).mean()
    print(f"  p{q} = {np.percentile(plain, q):3.0f} ms: {m:.3%} miss, burn rate {m / (1 - OBJECTIVE):5.2f}, "
          f"copies {w[1] / w[0]:5.1%} of the work")
names = s11["simulate"].__globals__
for hiccup in (0.04, 0.08):
    names["HICCUP"] = hiccup
    plain, _ = s11["simulate"]()
    after = np.percentile(plain, 95)
    lat, w = s11["simulate"](hedge=after / 1000)
    print(f"Part III: hiccups {hiccup:.0%}: unhedged miss {(plain > TARGET).mean():.2%}; a copy after p95 = "
          f"{after:.0f} ms: {(lat > TARGET).mean():.3%} miss, copies {w[1] / w[0]:.1%} of the work")
names["HICCUP"], names["RATE"] = 0.02, 60.0
plain, _ = s11["simulate"]()
lat, w = s11["simulate"](hedge=np.percentile(plain, 95) / 1000)
print(f"Part IV: at 60 requests a second, unhedged miss {(plain > TARGET).mean():.2%}; hedged after p95 "
      f"{(lat > TARGET).mean():.3%} miss, copies {w[1] / w[0]:.1%} of the work")
