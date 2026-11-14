"""Stage 5: the plan as a public record. The best plan at the stopping budget, in the
series' order, scheduled at 10 hours a week from Monday 16 November 2026 (our
assumptions), with a milestone at each project's end: the artefacts a stranger can
rerun, and the lines they show."""
import contextlib
import datetime as dt
import io
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
with contextlib.redirect_stdout(io.StringIO()):
    s7 = runpy.run_path(str(HERE / "s07_marginal.py"), run_name="import")
START, PER_WEEK = dt.date(2026, 11, 16), 10
ARTEFACTS = "README with the commands, tests on a clean copy, captured outputs, a write-up"
covers, lines = s7["covers"], s7["lines"]
plan = sorted(s7["s6"]["best"](lines, s7["stop"])[0],
              key=lambda p: (int(p["book"]), int(p["chapter"])))
week = 0
for p in plan:
    weeks = int(p["pages"]) * 2 // PER_WEEK
    end = START + dt.timedelta(weeks=week + weeks) - dt.timedelta(days=1)
    print(f"{end:%Y-%m-%d}  B{p['book']} ch. {p['chapter']}, {p['title']}")
    shown = ", ".join(k for k in lines if covers(p, k) and k != "python")
    print(f"            shows: {shown}")
    week += weeks
uncovered = sorted(k for k in lines if not any(covers(p, k) for p in plan))
print(f"{len(plan)} projects, {week * PER_WEEK} hours, {week} weeks, ending {end:%Y-%m-%d}")
print(f"each milestone: {ARTEFACTS}")
print(f"not covered, said so in the plan: {', '.join(uncovered)}")
