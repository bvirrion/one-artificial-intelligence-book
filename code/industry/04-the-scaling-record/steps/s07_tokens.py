"""Data over time: training tokens per parameter in the reports of models.csv, against the
compute-optimal ratio of about 20 (Book 6); for a mixture of experts, per active parameter."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
rows = list(csv.DictReader((ROOT / "data/industry/models.csv").open(encoding="utf8")))
for r in rows:
    if r["tokens"]:
        used = float(r["active"] or r["parameters"])
        ratio = float(r["tokens"]) / used
        mark = "  (per active parameter)" if r["active"] else ""
        print(f"{r['date'][:7]} {r['model']:15} {ratio:6.1f} tokens per parameter{mark}")
