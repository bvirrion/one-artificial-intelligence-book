"""Write chapter 24's figure data: coverage of the research-engineer lines against hours for the
greedy plan and the best plan at each budget (s07), and the plan's timeline in weeks (s08)."""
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


s7, s8 = step("s07_marginal.py"), step("s08_plan.py")
OUT.mkdir(parents=True, exist_ok=True)
with (OUT / "coverage.csv").open("w", encoding="utf8", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["hours", "greedy", "best"])
    for h, g, b in s7["rows"]:
        w.writerow([h, round(100 * g, 1), round(100 * b, 1)])
with (OUT / "timeline.csv").open("w", encoding="utf8", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["y", "start", "weeks", "label"])
    start = 0
    for y, p in enumerate(s8["plan"]):
        weeks = int(p["pages"]) * 2 // s8["PER_WEEK"]
        w.writerow([y, start, weeks, f"B{p['book']} ch.~{p['chapter']}"])
        start += weeks
