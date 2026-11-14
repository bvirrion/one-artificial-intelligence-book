"""Exercise 4: the CAC's announcements of generative AI services filed and of applications
registered, 2026: growth per period, at an annual rate, and the ratio of registrations."""
import csv
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
rows = list(csv.DictReader((ROOT / "data/industry/cac_filings.csv").open(encoding="utf8")))
start = int(rows[0]["filed_services"]) - int(rows[0]["new_in_period"])
print(f"2025-12-31  filed {start:5d}  (796 less the 48 stated new)")
prev, prev_day = start, date(2025, 12, 31)
for r in rows:
    filed, new = int(r["filed_services"]), int(r["new_in_period"])
    assert filed - prev == new
    d = date.fromisoformat(r["as_of"])
    rate = (filed / prev) ** (365.25 / (d - prev_day).days) - 1
    print(f"{d}  filed {filed:5d}  new {new:4d}  annual rate {rate:6.1%}"
          f"  registered {int(r['registered_apps']):4d}  ratio {int(r['registered_apps']) / filed:.3f}")
    prev, prev_day = filed, d
