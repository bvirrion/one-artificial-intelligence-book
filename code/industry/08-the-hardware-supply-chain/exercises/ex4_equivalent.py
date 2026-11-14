"""Exercise 4: the number of equal-sized firms that would give each stage's index."""
from common import step

s = step("s02_hhi.py")
for (stage, _basis, period), g in s["groups"].items():
    if g[0]["share"] is None or period not in ("2026Q2", "2026-11"):
        continue
    named = [r["share"] for r in g if r["firm"] != "Others"]
    others = sum(r["share"] for r in g if r["firm"] == "Others")
    low, high = s["hhi"](named, others)
    print(f"{stage:18} {period}: {10_000 / high:.2f} to {10_000 / low:.2f} equal firms")
