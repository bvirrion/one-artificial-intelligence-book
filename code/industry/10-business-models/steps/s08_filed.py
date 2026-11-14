"""Statements of run-rate revenue as their firms published them, and the one lab's filed
revenue and cost of revenue: gross margin by period, and run-rate against booked revenue."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


statements = load("runrate_statements.csv")
for s in statements:
    print(f"{s['stated']} {s['firm']:9} {s['what']:11} as of {s['as_of']}:"
          f" {s['qualifier']} ${float(s['usd_bn']):.0f}bn")

filed = {r["period"]: r for r in load("filed_revenue.csv")}
print("gross margin, filed:", ", ".join(
    f"{p} {1 - float(r['cost_of_revenue_musd']) / float(r['revenue_musd']):.1%}"
    for p, r in filed.items() if r["cost_of_revenue_musd"]))

quarters = [r for r in filed.values() if r["kind"] == "quarter"]
for i, q in enumerate(quarters[3:], start=3):
    year, n = q["period"].split("-Q")
    end = f"{year}-{3 * int(n):02d}"
    said = [float(s["usd_bn"]) for s in statements
            if s["firm"] == "Anthropic" and s["as_of"] == end]
    if said:
        ttm = sum(float(r["revenue_musd"]) for r in quarters[i - 3:i + 1]) / 1e3
        x4 = 4 * float(q["revenue_musd"]) / 1e3
        print(f"{q['period']}: quarter x4 ${x4:.1f}bn, trailing four quarters ${ttm:.1f}bn,"
              f" run-rate ${said[0]:.0f}bn = {said[0] / ttm:.2f}x trailing")
