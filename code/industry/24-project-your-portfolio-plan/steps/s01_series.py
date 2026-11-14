"""Stage 1: the series as data. The 70 project chapters of the outline, by book: how many,
their planned pages, and how many need a rented GPU for their reference run."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def load(name):
    return list(csv.DictReader((ROOT / "data/industry" / name).open(encoding="utf8")))


projects = load("series_projects.csv")
by_book = Counter(int(p["book"]) for p in projects)
gpu = Counter(int(p["book"]) for p in projects if p["gpu_tier"] == "1")
print(f"{'book':>4}  {'title':50} projects  GPU tier")
for book, n in sorted(by_book.items()):
    title = next(p["book_title"] for p in projects if int(p["book"]) == book)
    print(f"{book:>4}  {title[:50]:50} {n:8}  {gpu[book]:8}")
pages = sum(int(p["pages"]) for p in projects)
print(f"all   {len(projects)} projects in {len(by_book)} books, {pages:,} planned pages, "
      f"{sum(gpu.values())} GPU tier")
