"""How fast prices fall: the cheapest price of one fixed capability (Epoch AI's lowest
prices for GPT-4's score on PhD-level science questions) on a log scale, and tier prices."""
import csv
import math
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def blended(r, inputs=3, outputs=1):
    return (inputs * r["input"] + outputs * r["output"]) / (inputs + outputs)


def years(d, start):
    return (date.fromisoformat(d) - date.fromisoformat(start)).days / 365.25


def factor_per_year(points):
    """Least squares of log price on years: the factor by which the price falls a year."""
    xs, ys = [x for x, _ in points], [math.log(p) for _, p in points]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    slope /= sum((x - mx) ** 2 for x in xs)
    return math.exp(-slope)


def halving_months(factor):
    return 12 * math.log(2) / math.log(factor)


prices = load("api_prices_history.csv")
for r in prices:
    r["input"], r["output"] = float(r["input_usd_m"]), float(r["output_usd_m"])

fixed = load("price_fixed_capability.csv")
pts = [(years(r["date"], fixed[0]["date"]), float(r["usd_m_blended"])) for r in fixed]
f = factor_per_year(pts)
print(f"fixed capability, our fit on {len(pts)} points: {f:.1f}x a year,"
      f" price halves every {halving_months(f):.1f} months")
for r in load("price_decline_rates.csv"):
    k = float(r["factor_per_year"])
    print(f"  Epoch, {r['measure']:43} {k:4.0f}x a year:"
          f" halves in {halving_months(k):4.1f} months")

for tier in ("Opus", "Haiku", "Flash"):
    line = [r for r in prices if tier in r["model"].split()]
    first, last = line[0], line[-1]
    span = years(last["date"], first["date"])
    ratio = blended(last) / blended(first)
    print(f"tier {tier:5}: {first['model']:16} to {last['model']:16} {blended(first):6.3f} to"
          f" {blended(last):6.3f}, x{ratio:.2f} in {span:.1f} years")
