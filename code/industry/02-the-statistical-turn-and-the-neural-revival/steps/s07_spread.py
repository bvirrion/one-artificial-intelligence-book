"""Five dated results in which a learned system beat the previous approach on a shared task,
typed from the ledger's sources: both scores, and for an error the share of it removed."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
rows = list(csv.DictReader((ROOT / "data/industry/spread.csv").open(encoding="utf8")))
for r in rows:
    new, old = float(r["new"]), float(r["old"])
    cut = f", {1 - new / old:.0%} less" if r["higher_is_better"] == "no" else ""
    print(f"{r['year']} {r['new_system'][:20]:20} {new:5g} vs {old:5g} "
          f"{r['old_system'][:20]:20} {r['measure']}{cut}")
