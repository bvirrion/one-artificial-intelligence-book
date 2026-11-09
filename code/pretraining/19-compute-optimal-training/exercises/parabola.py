"""Exercise 5: the first budget's optimum from parabolas in ln P through three, five and seven runs."""
import numpy as np
from lab.scaling import GRIDS, run_point

rows = sorted((run_point(p) for p in GRIDS["budget"]), key=lambda r: r["parameters"])
x = np.log([r["parameters"] for r in rows])
y = np.array([r["held_out"] for r in rows])
best = int(np.argmin(y))
for k in (3, 5, 7):
    lo = min(max(best - k // 2, 0), len(rows) - k)
    c2, c1, c0 = np.polyfit(x[lo:lo + k], y[lo:lo + k], 2)
    rms = np.sqrt(np.mean((np.polyval([c2, c1, c0], x[lo:lo + k]) - y[lo:lo + k]) ** 2))
    print(f"{k} runs ({rows[lo]['name']} to {rows[lo + k - 1]['name']}): optimum near P {np.exp(-c1 / (2 * c2)):,.0f}, "
          f"loss {c0 - c1**2 / (4 * c2):.3f}, rms {rms:.4f}")
