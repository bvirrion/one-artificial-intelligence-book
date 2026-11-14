"""Weekend problem: the 10^26 question, from Epoch's table (the 3 largest estimates each year),
the hardware table, and the rules of this chapter."""
from datetime import date

import numpy as np
from common import step


def calendar(d):
    """A date as a decimal calendar year (2025-01-01 -> 2025.0)."""
    return 1 + (date.fromisoformat(d).toordinal() - 1) / 365.2425


s = step("s06_selection.py")
top = s["top_per_year"](s["rows"])
t = np.array([calendar(r["date"]) for r in top])
y = np.log2([float(r["compute"]) for r in top])


def crossing(t, y, target=1e26):
    slope, icpt = np.polyfit(t, y, 1)
    return (np.log2(target) - icpt) / slope, 12 / slope


when, months = crossing(t, y)
rng = np.random.default_rng(0)
boot = [crossing(t[i], y[i])[0] for i in (rng.integers(0, len(t), len(t)) for _ in range(1000))]
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"Part I: {len(top)} models; doubling {months:.1f} months; trend reaches 1e26 at {when:.2f} "
      f"(95% {lo:.2f} to {hi:.2f})")
first = min((r for r in s["rows"] if float(r["compute"]) >= 1e26), key=lambda r: r["date"])
print(f"  the same trend reaches 1e27 at {crossing(t, y, 1e27)[0]:.2f}")
print(f"  first row at or above 1e26: {first['date']} {first['model']} "
      f"{float(first['compute']):.2g} ({first['confidence']})")
for label, sub in (("frontier", s["subsets"]["Epoch's frontier models"]), ("all", s["rows"])):
    tt = np.array([calendar(r["date"]) for r in sub])
    yy = np.log2([float(r["compute"]) for r in sub])
    print(f"Part II: {label:8} trend reaches 1e26 at {crossing(tt, yy)[0]:.2f}")
sure = [r for r in s["rows"] if r["confidence"] != "Speculative"]
top2 = s["top_per_year"](sure)
t2 = np.array([calendar(r["date"]) for r in top2])
w2, m2 = crossing(t2, np.log2([float(r["compute"]) for r in top2]))
print(f"Part II: without Speculative rows, 3 largest each year: {len(top2)} models, {m2:.1f} months, "
      f"1e26 at {w2:.2f}")
h = step("s08_hardware.py")
ppd = h["per_dollar"][-1]
for util in (0.3, 0.5):
    cost = 1e26 / (util * 90 * 86400 * ppd)
    cards = 1e26 / (util * 90 * 86400 * ppd * 1999)
    print(f"Part III: {cards:,.0f} cards")
    print(f"Part III: 1e26 FLOP in 90 days at {util:.0%} of peak on RTX 5090s: ${cost / 1e9:.2f}B of cards")
hw = 12 / np.polyfit(h["t"], np.log2(h["per_dollar"]), 1)[0]
print(f"Part III: per year compute x{2 ** (12 / months):.2f}, FLOP per dollar x{2 ** (12 / hw):.2f}, "
      f"price of the largest run x{2 ** (12 / months - 12 / hw):.2f}")
print(f"Part IV: 6PD total/active for DeepSeek-V3 = {671 / 37:.1f}; Gopher 6.31/5.04 = {6.31 / 5.04:.2f}, "
      f"6.31/5.76 = {6.31 / 5.76:.2f}")
