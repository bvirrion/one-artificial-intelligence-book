"""The map: for each technical family, the share of postings whose qualifications name a
keyword of each book, with the outline's reading path marked; then where they disagree."""
import contextlib
import io
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
with contextlib.redirect_stdout(io.StringIO()):
    s06 = runpy.run_path(str(Path(__file__).with_name("s06_books.py")))
FAMILY_PATHS, reading = s06["FAMILY_PATHS"], s06["reading"]
SHORT = ["res.sci", "res.eng", "infra", "softw", "applied"]
BOOKS = sorted({int(b) for r in s06["load"]("keyword_books.csv")
                for b in r["books"].split(";") if b})
WIDE, RARE = 0.25, 0.05

rows = s06["load"]("jobs_books.csv")
fam = s06["load"]("jobs_families.csv")
share = {}
for f in FAMILY_PATHS:
    n = sum(int(r["with_qualifications"]) for r in fam if r["family"] == f)
    for b in BOOKS:
        share[f, b] = sum(int(r["postings"]) for r in rows
                          if r["family"] == f and int(r["book"]) == b) / n
print(f"{'book':9}" + "".join(f"{b:>4} " for b in BOOKS).rstrip())
for f, short in zip(FAMILY_PATHS, SHORT, strict=True):
    cells = [f"{round(100 * share[f, b]):4}" + ("*" if b in reading(f) else " ")
             for b in BOOKS]
    print(f"{short:9}" + "".join(cells).rstrip())
print("percent of postings with qualifications; * on the outline's reading path\n")
for f in FAMILY_PATHS:
    wide = [b for b in BOOKS if share[f, b] >= WIDE and b not in reading(f)]
    rare = [b for b in reading(f) if b in BOOKS and share[f, b] < RARE]
    print(f"{f:28} off the path, {WIDE:.0%}+: {wide or '-'};",
          f"on it, under {RARE:.0%}: {rare or '-'}")
