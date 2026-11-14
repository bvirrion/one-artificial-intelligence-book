"""Exercise 2: the three data revenue lines, year on year, with what each line includes."""
from common import step

s = step("s01_deals.py")
rows = s["load"]("data_revenue.csv")
for firm in dict.fromkeys(r["firm"] for r in rows):
    mine = [r for r in rows if r["firm"] == firm]
    values = [float(r["value_musd"]) for r in mine]
    steps = ", ".join(f"{b / a - 1:+.0%}" for a, b in zip(values, values[1:], strict=False))
    print(f"{firm:12} {' -> '.join(f'{v:.1f}' for v in values)} $M ({steps}); includes {mine[0]['includes']}")
DATA_GROWTH_2023 = 84.9  # the 10-K: the data offering "accounted for $84.9 million of the growth"
print(f"Shutterstock: data offering's share of 2023 growth: {DATA_GROWTH_2023 / (137.323 - 38.520):.1%}")
