"""Exercise 8: s13's plan and its fixed fleet against demand from 0.8 to 1.6 times the forecast."""
import numpy as np
from _sim import minutes

ns = minutes()
HEADROOM, WARM, FIXED = 0.8, 0, 19  # s13's plan and fixed fleet
week = range(7, 14)
print("demand x  plan: above  worker-hours   fixed 19: above")
for scale in (0.8, 1.0, 1.2, 1.3, 1.4, 1.6):
    plan = [ns["score"](r * scale, ns["serving"](ns["seasonal"](r * scale, HEADROOM, ns["SLOW"]), ns["SLOW"]), week)
            for r in ns["fresh"]]
    fixed = [ns["score"](r * scale, np.full(len(r), FIXED), week)[0] for r in ns["fresh"]]
    print(f"{scale:8} {np.mean([a for a, _ in plan]):12.2%} {np.mean([h for _, h in plan]):13.0f}"
          f" {np.mean(fixed):17.2%}")
