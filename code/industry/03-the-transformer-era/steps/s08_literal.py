"""How fast the word spread, counted again: of the titles arXiv's search returned, those that
contain the string 'transformer' itself. The search also matches 'transform' and its forms."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
path = ROOT / "data/industry/arxiv_transformer.csv"
rows = list(csv.DictReader(path.open(encoding="utf8")))
counts = {int(r["year"]): int(r["literal_titles"]) for r in rows}
hits = {int(r["year"]): int(r["search_hits"]) for r in rows}
previous = None
for year, n in counts.items():
    growth = f"x{n / previous:.2f}" if previous else ""
    print(f"{year}: {n:5,} titles, {n / hits[year]:4.0%} of the hits {growth}")
    previous = n
first, last = counts[2017], counts[2025]
print(f"2025 over 2017: x{last / first:.0f}; in 2016, before the paper: {counts[2016]}")
