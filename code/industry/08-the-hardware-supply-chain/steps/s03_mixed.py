"""A memory slide built the quick way: each supplier at the largest share any report gives it,
whatever the basis or the quarter, and the index computed on the result."""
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


best = {}
for r in rows:
    if r["stage"] == "HBM" and r["share"] > best.get(r["firm"], (0,))[0]:
        best[r["firm"]] = (r["share"], r["basis"], r["period"])
for firm, (share, basis, period) in best.items():
    print(f"{firm:9} {share:3.0f}%  ({basis}, {period})")
shares = [s for s, _, _ in best.values()]
print(f"total {sum(shares):.0f}%, HHI {hhi(shares)[0]:,.0f}")
one = [r["share"] for r in groups["HBM", "revenue", "2026Q2"]]
print(f"one basis, one quarter (revenue, 2026Q2): total {sum(one):.0f}%, "
      f"HHI {hhi(one)[0]:,.0f}")
