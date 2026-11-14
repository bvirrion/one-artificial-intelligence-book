"""The texts in time: how long each binding text took from adoption to effect, and how many
binding texts were in effect at each year's end, with or without a number about compute."""
import csv
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


def day(s):
    return date.fromisoformat(s) if s else None


texts = [r for r in load("instruments.csv") if r["binding"] == "yes" and r["effective"]]
with_number = {t["instrument"] for t in load("thresholds.csv")}

print("adopted     in effect   days  text")
for r in sorted(texts, key=lambda r: r["effective"]):
    lag = (day(r["effective"]) - day(r["adopted"])).days
    mark = "  *" if r["instrument"] in with_number else ""
    print(f"{r['adopted']}  {r['effective']}  {lag:4d}  {r['instrument']}{mark}")

print("\nyear end   in effect   with a compute number (*)")
for year in range(2022, 2028):
    end = date(year, 12, 31)
    live = [r for r in texts if day(r["effective"]) <= end
            and not (r["ended"] and day(r["ended"]) <= end)]
    n = sum(r["instrument"] in with_number for r in live)
    print(f"{end}  {len(live):9d}   {n:d}")
