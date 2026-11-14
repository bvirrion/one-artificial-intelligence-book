"""Exercise 7: the programme multiplier as the final run grows, all other inputs at base: the
fixed lines (data, staff) dominate small runs, compute dominates large ones."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import costmodel as cm  # noqa: E402

x = {k: v[1] for k, v in cm.ranges().items()}
price = x["gpu_hour_price"]
for final in (1e6, 1e7, 1e8, 1e9, 1e10):
    total = cm.programme_cost(x, final / price)
    print(f"final run ${final / 1e6:8,.0f}M: programme ${total / 1e6:9,.1f}M, {total / final:6.2f} x")
fixed = x["data"] + x["staff"] * x["loading"] * x["median_wage"]
limit = 1 + x["experiments"] + x["failures"]
print(f"fixed lines ${fixed / 1e6:.2f}M; large-run limit {limit:.2f} x;"
      f" multiplier 4 at a final run of ${fixed / (4 - limit) / 1e6:.1f}M")
