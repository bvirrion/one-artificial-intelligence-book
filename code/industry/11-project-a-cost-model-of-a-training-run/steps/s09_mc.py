"""Stage 5 continued, all at once: 10,000 draws of every assumed input from its range, and the
programme cost and the programme multiplier (programme over final run) at P10, P50 and P90."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import costmodel as cm  # noqa: E402

rng = cm.ranges()
for r in cm.runs().values():
    def total(x, hours=r.gpu_hours):
        return cm.programme_cost(x, hours)

    def multiplier(x, hours=r.gpu_hours):
        return cm.programme_cost(x, hours) / (hours * x["gpu_hour_price"])

    cost = np.percentile(cm.monte_carlo(total, rng), [10, 50, 90]) / 1e6
    mult = np.percentile(cm.monte_carlo(multiplier, rng), [10, 50, 90])
    print(f"{r.name}: programme P10 ${cost[0]:.1f}M, P50 ${cost[1]:.1f}M,"
          f" P90 ${cost[2]:.1f}M")
    print(f"  multiplier P10 {mult[0]:.1f}, P50 {mult[1]:.1f}, P90 {mult[2]:.1f}")
