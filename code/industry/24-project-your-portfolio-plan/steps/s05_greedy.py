"""Stage 3: a greedy plan: the project covering the most lines not yet covered, the first in
the series on a tie, until none adds a line. No budget, and no check of what it holds."""
import contextlib
import io
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
with contextlib.redirect_stdout(io.StringIO()):
    s3 = runpy.run_path(str(HERE / "s03_target.py"), run_name="import")
    s4 = runpy.run_path(str(HERE / "s04_cover.py"), run_name="import")
projects, covers, hours = s4["projects"], s4["covers"], lambda p: int(p["pages"]) * 2.0


def greedy(lines):
    plan, left = [], set(lines)
    while gain := max(len({k for k in left if covers(p, k)}) for p in projects):
        pick = next(p for p in projects if len({k for k in left if covers(p, k)}) == gain)
        plan.append(pick)
        left -= {k for k in left if covers(pick, k)}
    return plan, left


def redundant(plan, lines):
    return [p for p in plan if all(any(covers(q, k) for q in plan if q is not p)
                                   for k in lines if covers(p, k))]


lines = s3["lines"]
plan, left = greedy(lines)
seen = set()
for p in plan:
    new = {k for k in lines if covers(p, k)} - seen
    seen |= new
    gpu = " (GPU tier)" if p["gpu_tier"] == "1" else ""
    print(f"B{p['book']:>2} ch.{p['chapter']:>2} {p['title'][:32]:32} new {len(new)}{gpu}")
print(f"{len(plan)} projects, {sum(hours(p) for p in plan):.0f} hours; lines covered "
      f"{len(lines) - len(left)} of {len(lines)}; uncovered: {', '.join(sorted(left))}")
extra = redundant(plan, [k for k in lines if k != "python"])
print(f"redundant projects: {', '.join(p['title'] for p in extra) or 'none'}")
