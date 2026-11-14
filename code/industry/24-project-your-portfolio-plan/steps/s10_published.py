"""The plan again, from published books only. As of November 2026, Books 1 to 6, 8 to 11
and 16 to 19 are published; Books 7 and 12 to 15 are not, and Books 20 to 22 have no
projects. The same lines, budget, rule, start and pace as the plan of step 8."""
import contextlib
import datetime as dt
import io
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
with contextlib.redirect_stdout(io.StringIO()):
    s8 = runpy.run_path(str(HERE / "s08_plan.py"), run_name="import")
PUBLISHED = {1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 16, 17, 18, 19}      # as of November 2026
s6, s7, covers, lines = s8["s7"]["s6"], s8["s7"], s8["covers"], s8["lines"]
full, budget = s8["plan"], s7["stop"]
missing = [f"B{p['book']} ch. {p['chapter']}" for p in full
           if int(p["book"]) not in PUBLISHED]
print(f"full plan: {s7['weight'](full):.0%} of the role's weight")
print(f"  not published: {', '.join(missing)}")
s6["projects"][:] = [p for p in s6["projects"] if int(p["book"]) in PUBLISHED]
print(f"published: {len(s6['projects'])} of 70 projects")
plan = sorted(s6["best"](lines, budget)[0],
              key=lambda p: (int(p["book"]), int(p["chapter"])))
week = 0
for p in plan:
    week += int(p["pages"]) * 2 // s8["PER_WEEK"]
    end = s8["START"] + dt.timedelta(weeks=week) - dt.timedelta(days=1)
    print(f"{end:%Y-%m-%d}  B{p['book']} ch. {p['chapter']}, {p['title']}")
    shown = ", ".join(k for k in lines if covers(p, k) and k != "python")
    print(f"            shows: {shown}")
uncovered = sorted(k for k in lines if not any(covers(p, k) for p in plan))
hours, share = week * s8["PER_WEEK"], s7["weight"](plan)
print(f"{len(plan)} projects, {hours} hours; {share:.0%} of the role's weight")
print(f"not covered: {', '.join(uncovered[:4])},")
print(f"  {', '.join(uncovered[4:])}")
