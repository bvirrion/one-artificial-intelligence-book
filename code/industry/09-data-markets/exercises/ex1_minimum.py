"""Exercise 1: Reddit's filed figures checked against each other: the contract value spread over
its term, the minimum the S-1 expected in 2024, and the growth of other revenue in the 10-K."""
from common import step

s = step("s03_annual.py")
reddit = next(d for d in s["deals"] if d["licensor"] == "Reddit" and d["value"])
low, high = s["per_year"](reddit)
rev = {r["year"]: float(r["value_musd"]) for r in s["load"]("data_revenue.csv") if r["firm"] == "Reddit"}
print(f"contract value a year: ${low:.1f}M to ${high:.1f}M; S-1 minimum for 2024: $66.4M")
print(f"other revenue: 2023 ${rev['2023']:.1f}M, 2024 ${rev['2024']:.1f}M, growth ${rev['2024'] - rev['2023']:.1f}M")
