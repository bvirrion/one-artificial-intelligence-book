"""Exact data for chapter 20's charts. tools.csv: for each language or tool (rows, y) and each
sub-family (columns, x), the percentage of the sub-family's postings that name it. wages.csv:
for each occupation, the 10th percentile, median and 90th percentile annual wage in thousands
of dollars, May 2025."""
import contextlib
import csv
import io
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
OUT = ROOT / "figdata" / "industry" / HERE.name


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
    s4 = run("s04_languages.py")
    write("tools.csv", ["x", "y", "share"],
          [[x, y, round(100 * s4["share"][s, t])] for y, t in enumerate(s4["tools"])
           for x, s in enumerate(s4["SUBS"])])
    s5 = run("s05_occupation.py")
    write("wages.csv", ["y", "p10", "p50", "p90"],
          [[y] + [round(s5["v"][o, f"annual wage {k}"] / 1000, 2) for k in
                  ("10th percentile", "median", "90th percentile")] for y, o in enumerate(s5["occ"])])


if __name__ == "__main__":
    main()
