"""Problem: the full bill of a hypothetical 2027 model. A compute budget, the record's delivered
FLOP/s per GPU, a year of hardware price-performance gain at chapter 4's doubling time, the
programme ranges of this chapter, and serving at two demand plateaus. Every input is invented or
taken from this book's tables, and said so."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import costmodel as cm  # noqa: E402

BUDGET = 5e26               # FLOP of the final run (invented)
DELIVERED = 340e12          # FLOP/s a GPU delivers, as both records did (stage 1)
DAYS = 120                  # length of the final run (invented)
DOUBLING = 52               # months, chapter 4's price-performance doubling time
THROUGHPUT = 2_000          # tokens a second a GPU serves (stage 4's assumption)

rng = cm.ranges()
gain = 2 ** (12 / DOUBLING)
hours = BUDGET / DELIVERED / 3600
print(f"1. GPU-hours: {hours / 1e6:.1f}M")
print(f"2. GPUs for {DAYS} days: {hours / (DAYS * 24):,.0f}")
price_2027 = {k: v / gain for k, v in zip(("low", "base", "high"), rng["gpu_hour_price"], strict=True)}
print(f"3. a year of gain divides prices by {gain:.3f}: base ${price_2027['base']:.2f} a GPU-hour")
x = {k: v[1] for k, v in rng.items()} | {"gpu_hour_price": price_2027["base"]}
final = hours * price_2027["base"]
print(f"4. final run at base: ${final / 1e6:,.1f}M")
print(f"5. at the low price: ${hours * price_2027['low'] / 1e6:,.1f}M")
total = cm.programme_cost(x, hours)
print(f"6-7. programme at base: ${total / 1e6:,.1f}M, {total / final:.2f} x the final run")
lines = {"experiments": final * x["experiments"], "failed runs": final * x["failures"],
         "data": x["data"], "staff": x["staff"] * x["loading"] * x["median_wage"]}
big = max(lines, key=lines.get)
print(f"8. largest line after the final run: {big}, ${lines[big] / 1e6:,.1f}M")
r27 = rng | {"gpu_hour_price": tuple(price_2027.values())}
cost = np.percentile(cm.monte_carlo(lambda d: cm.programme_cost(d, hours), r27), [10, 50, 90])
mult = np.percentile(cm.monte_carlo(
    lambda d: cm.programme_cost(d, hours) / (hours * d["gpu_hour_price"]), r27), [10, 50, 90])
print(f"9. programme P10 ${cost[0] / 1e6:,.0f}M, P50 ${cost[1] / 1e6:,.0f}M, P90 ${cost[2] / 1e6:,.0f}M")
print(f"10. multiplier P10 {mult[0]:.2f}, P50 {mult[1]:.2f}, P90 {mult[2]:.2f}")
top = cm.tornado(lambda d: cm.programme_cost(d, hours), r27)[:2]
print("11. largest swings: " + ", ".join(f"{n} ${(hi - lo) / 1e6:,.0f}M" for n, lo, hi in top))
per_m = cm.cost_per_million(price_2027["base"], THROUGHPUT)
print(f"12. serving: ${per_m:.4f} a million tokens")
for i, plateau in ((13, 1e12), (14, 10e12)):
    year = cm.serving_year(cm.demand(plateau), per_m)
    print(f"{i}. plateau {plateau / 1e12:.0f}T a day: serving ${year / 1e6:,.1f}M a year,"
          f" {year / total:.2f} x the programme")
slow = hours / 0.75 * price_2027["base"]
print(f"16. at 25% less delivered FLOP/s: final run ${slow / 1e6:,.1f}M")
