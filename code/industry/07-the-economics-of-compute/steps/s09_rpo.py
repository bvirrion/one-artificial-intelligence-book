"""Remaining performance obligations as four firms report them: contracted revenue not yet
recognised, against a year of each firm's revenue and of its cloud segment's."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
rows = list(csv.DictReader((ROOT / "data/industry/rpo.csv").open(encoding="utf8")))

print(f"{'':10} {'as of':10} {'RPO':>8} {'years of revenue':>17} {'of cloud revenue':>17}")
for r in rows:
    rpo = float(r["rpo_busd"])
    years = rpo / float(r["annual_revenue_busd"]), rpo / float(r["cloud_revenue_busd"])
    print(f"{r['firm']:10} {r['as_of']} ${rpo:6.1f}B {years[0]:17.1f} {years[1]:17.1f}")
    print(f"{'':12}{r['measure']}")
    print(f"{'':12}{r['timing']}")
