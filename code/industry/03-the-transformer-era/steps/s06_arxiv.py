"""How fast the word spread: arXiv's search for 'transformer' in computer-science titles, results
by year of submission, typed from the search on 2026-11-13 (a query a year, ledger F22)."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
path = ROOT / "data/industry/arxiv_transformer.csv"
rows = list(csv.DictReader(path.open(encoding="utf8")))
counts = {int(r["year"]): int(r["search_hits"]) for r in rows}
previous = None
for year, n in counts.items():
    growth = f"x{n / previous:.2f}" if previous else ""
    print(f"{year}: {n:5,} titles {'#' * round(n / 100):40} {growth}")
    previous = n
first, last = counts[2016], counts[2025]
print(f"2025 over 2016: x{last / first:.1f}; in 2016, before the paper: {first}")
