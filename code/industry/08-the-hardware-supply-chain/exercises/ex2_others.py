"""Exercise 2: how much the unnamed "Others" can move the foundry index, and whether it can move
it across the guidelines' 1,800 line."""
from common import step

s = step("s02_hhi.py")
for period in ("2025Q2", "2026Q2"):
    g = s["groups"]["foundry", "pure-foundry share", period]
    named = [r["share"] for r in g if r["firm"] != "Others"]
    others = sum(r["share"] for r in g if r["firm"] == "Others")
    low, high = s["hhi"](named, others)
    print(f"{period}: Others {others:.0f}%; HHI {low:,.0f} to {high:,.0f}; spread {high - low:.0f};"
          f" TSMC alone {named[0] ** 2:,.0f}")
    print(f"    Others as {others:.0f} firms of 1%: {low + others:,.0f}")
