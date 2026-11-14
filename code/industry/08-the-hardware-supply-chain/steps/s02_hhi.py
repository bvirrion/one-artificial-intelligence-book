"""The Herfindahl-Hirschman index of each stage on one basis and one period at a time,
with the range that a residual "Others" leaves open."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


rows = load("supply.csv")
groups = {}  # one group per stage, basis and period: the unit a share is measured on
for r in rows:
    r["share"] = float(r["share_pct"]) if r["share_pct"] else None
    groups.setdefault((r["stage"], r["basis"], r["period"]), []).append(r)


def hhi(shares, others=0.0):
    """Sum of squared percentage shares. A residual of unnamed firms adds between nothing
    (many tiny firms) and its own square (one firm): the index is a range."""
    named = sum(s * s for s in shares)
    return named, named + others * others


print(f"{'stage':18} {'period':7} {'basis':23} {'total':>6} {'HHI':>13}")
for (stage, basis, period), g in groups.items():
    if g[0]["share"] is None:
        continue  # named suppliers without shares: no index
    named = [r["share"] for r in g if r["firm"] != "Others"]
    others = sum(r["share"] for r in g if r["firm"] == "Others")
    low, high = hhi(named, others)
    span = f"{low:,.0f}" if low == high else f"{low:,.0f}-{high:,.0f}"
    print(f"{stage:18} {period:7} {basis:23} {sum(named) + others:5.0f}% {span:>13}")
