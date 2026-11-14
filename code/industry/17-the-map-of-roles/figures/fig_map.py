"""Exact data for chapter 17's two charts. profile.csv: for ten keywords and the five technical
families, the share of postings naming the keyword in their qualifications. map.csv: for the
same families and every book with keywords, the share of postings with qualifications naming
one of the book's keywords, and whether the book is on the outline's reading path."""
import contextlib
import csv
import io
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
OUT = ROOT / "figdata" / "industry" / HERE.name
KEYS = ["machine learning", "language models", "reinforcement learning", "python", "pytorch",
        "accelerators", "inference", "security", "agents", "evaluation"]


def run(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="figure")


def write(name, header, rows):
    with (OUT / name).open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s3, s7 = run("s03_words.py"), run("s07_matrix.py")
    tech = s3["TECH"]
    rows = []
    for i, k in enumerate(KEYS):
        y = len(KEYS) - 1 - i                      # first keyword on top
        rows.append([y] + [round(s3["total"](s3["kw"], family=f, keyword=k, where="qualifications")
                                 / s3["total"](s3["fam"], family=f), 4) for f in tech])
    write("profile.csv", ["y"] + [f"f{j}" for j in range(len(tech))], rows)
    fams = list(s7["FAMILY_PATHS"])
    cells = []
    for j, f in enumerate(fams):
        for i, b in enumerate(s7["BOOKS"]):
            cells.append([i, j, round(100 * s7["share"][f, b]), int(b in s7["reading"](f))])
    write("map.csv", ["x", "y", "share", "path"], cells)
    write("path.csv", ["x", "y"], [[x, y] for x, y, _, p in cells if p])


if __name__ == "__main__":
    main()
