"""Write chapter 21's figure data: the requirement profiles (share of postings naming each
category, by group) and the quartile bands of posted ranges for the three states by family
(each band's lower edge plus half a band, in thousands of dollars)."""
import contextlib
import csv
import io
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/industry" / HERE.name


def step(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / name), run_name="figure")


def write(name, header, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


s2 = step("s02_profiles.py")
write("profiles.csv", ["x", "y", "share"],
      [[i, j, round(s2["share"][g, c])] for j, c in enumerate(s2["cats"]) for i, g in enumerate(s2["groups"])])
s4 = step("s04_by_location.py")
rows = []
for y, f in enumerate(s4["FAMILIES"]):
    b = {}
    for r in s4["rows"]:
        if r["rule"] == s4["TOP"] and r["family"] == f:
            b[int(r["band_k"])] = b.get(int(r["band_k"]), 0) + int(r["postings"])
    rows.append([y, *(s4["quantile"](b, q) + 5 for q in (.25, .5, .75)), sum(b.values())])
write("ranges.csv", ["y", "q25", "q50", "q75", "n"], rows)
