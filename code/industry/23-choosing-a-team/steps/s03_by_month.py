"""Value received by the month of leaving: salary so far plus the equity vested at the
grant price. Private shares cannot be sold, so their cash is the salary alone."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
MONTHS = [6, 11, 12, 13, 18, 24, 36, 48]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def vested(o, m):
    cliff, every = int(o["cliff_months"]), int(o["every_months"])
    if m < cliff:
        return 0.0
    last = cliff + (m - cliff) // every * every      # the last vesting month reached
    return min(1.0, last / (12 * int(o["years"])))


def received(o, m, cash=False):
    equity = int(o["grant"]) * vested(o, m)
    if cash and o["shares_sellable"] == "no":
        equity = 0.0
    return int(o["salary"]) * m / 12 + equity


offers = {r["offer"]: r for r in load("offers.csv")}
a, b = offers.values()
print(f"{'leave at month':16}" + "".join(f"{m:>9}" for m in MONTHS))
for name, o in offers.items():
    print(f"{name:16}" + "".join(f"{received(o, m) / 1e3:>8.0f}k" for m in MONTHS))
print(f"{'B in cash':16}" + "".join(f"{received(b, m, True) / 1e3:>8.0f}k" for m in MONTHS))
diff = [round(received(b, m) - received(a, m)) for m in range(1, 49)]
print(f"months of 48 with A ahead {sum(d < 0 for d in diff)}, "
      f"B ahead {sum(d > 0 for d in diff)}, equal {sum(d == 0 for d in diff)}; "
      f"B's largest lead {max(diff):,}")
behind = all(received(b, m, True) < received(a, m, True) for m in range(1, 49))
print(f"B behind in cash in every month: {behind}")
