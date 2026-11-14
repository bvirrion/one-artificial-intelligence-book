"""Write chapter 22's figure data: each project's five evidence components (0 or 1), one row per
project and component, in the order of the books and chapters, and the projects' labels."""
import contextlib
import csv
import io
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/industry" / HERE.name

with contextlib.redirect_stdout(io.StringIO()):
    s = runpy.run_path(str(HERE / "steps" / "s05_score.py"), run_name="figure")
OUT.mkdir(parents=True, exist_ok=True)
with (OUT / "score.csv").open("w", encoding="utf8", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["x", "y", "has", "label"])
    for y, r in enumerate(s["rows"]):
        for x, v in enumerate(s["score"][r["chapter"]]):
            w.writerow([x, y, v, f"B{r['book']} {r['chapter'][:2]}"])
with (OUT / "projects.csv").open("w", encoding="utf8", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["y", "label"])
    for y, r in enumerate(s["rows"]):
        w.writerow([y, f"B{r['book']} {r['chapter'][:2]}"])
