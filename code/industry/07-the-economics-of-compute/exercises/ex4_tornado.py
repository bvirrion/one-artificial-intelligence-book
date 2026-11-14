"""Exercise 4: how far each invented input moves the five-year TCO when it is halved or raised
by half, ranked by the swing."""
from common import step

s = step("s07_tco.py")
base = s["tco_per_hour"](5)[1]
swings = []
for r in s["table"]:
    if r["kind"] != "invented":
        continue
    lo, hi = (s["tco_per_hour"](5, dict(s["inputs"], **{r["item"]: float(r["value"]) * k}))[1]
              for k in (0.5, 1.5))
    swings.append((hi - lo, r["item"], lo, hi))
print(f"base ${base:.2f} a GPU-hour")
for swing, item, lo, hi in sorted(swings, reverse=True):
    print(f"  {item:24} x0.5 ${lo:.2f}  x1.5 ${hi:.2f}  swing ${swing:.2f}")
