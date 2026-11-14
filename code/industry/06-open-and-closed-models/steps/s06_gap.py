"""Each record in training compute set by a model without open weights, and the first
open-weight model to reach it: the months the open models took to catch up."""
import csv
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
table = csv.DictReader((ROOT / "data/industry/epoch_open.csv").open(encoding="utf8"))
rows = [r for r in table if r["compute"] and r["accessibility"]]
for r in rows:
    r["open"] = r["accessibility"].startswith("Open weights")
    r["flop"], r["day"] = float(r["compute"]), date.fromisoformat(r["date"])
rows.sort(key=lambda r: r["day"])

records, best = [], 0.0
for r in rows:  # each closed model that beat every earlier closed model
    if not r["open"] and r["flop"] > best:
        records.append(r)
        best = r["flop"]
lags = []
for rec in records:
    match = next((r for r in rows if r["open"] and r["flop"] >= rec["flop"]
                  and r["day"] >= rec["day"]), None)
    if match is None:
        print(f"{rec['model'][:22]:23}{rec['date']}  {rec['flop']:.1e}  not yet matched")
        continue
    months = (match["day"] - rec["day"]).days / 30.44
    lags.append(months)
    print(f"{rec['model'][:22]:23}{rec['date']}  {rec['flop']:.1e}  "
          f"{match['model'][:18]:19}{months:5.1f} months")
lags.sort()
print(f"{len(lags)} records matched; median lag {lags[len(lags) // 2]:.1f} months, "
      f"range {lags[0]:.1f} to {lags[-1]:.1f}")
