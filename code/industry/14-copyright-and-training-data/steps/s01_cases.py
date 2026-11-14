"""The lawsuits this chapter reads, one row per complaint as typed from the courts' papers:
the year filed, the court, who sued over what, and the case it was later joined to."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


rows = load("cases.csv")
complaints = [r for r in rows if r["kind"] == "complaint"]
for r in complaints:
    into = f"-> {r['into']} {r['joined']}" if r["into"] else ""
    print(f"{r['filed']}  {r['court']:16} {r['case']:28} {r['works']:9} {into}".rstrip())
courts = sorted({r["court"] for r in complaints})
years = sorted({r["filed"] for r in complaints})
joined = sum(bool(r["into"]) for r in complaints)
print(f"\n{len(complaints)} complaints, filed {years[0]}-{years[-1]},",
      f"docketed in {len(courts)} courts; {joined} later joined to another case")
