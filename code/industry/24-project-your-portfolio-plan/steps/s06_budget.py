"""Stage 4: a plan with a budget. Choose the projects that cover the most weight of the
role's lines, each weighted by the share of postings naming it, within a budget of
hours, and of equal plans the shortest: a small integer program solved exactly by
scipy's milp. Budget: 160 hours, four projects at the stated rate."""
import contextlib
import io
import runpy
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

HERE = Path(__file__).resolve().parent
with contextlib.redirect_stdout(io.StringIO()):
    s3 = runpy.run_path(str(HERE / "s03_target.py"), run_name="import")
    s4 = runpy.run_path(str(HERE / "s04_cover.py"), run_name="import")
projects, covers = s4["projects"], s4["covers"]
BUDGET = 160


def best(lines, budget, hours=lambda p: int(p["pages"]) * 2.0):
    n, m, h = len(projects), len(lines), np.array([hours(p) for p in projects])
    c = np.r_[1e-6 * h, -np.array(list(lines.values()))]    # the weight, then fewer hours
    a = np.zeros((m + 1, n + m))
    for j, k in enumerate(lines):          # line j counts only if a taken project covers it
        a[j, :n], a[j, n + j] = [-int(covers(p, k)) for p in projects], 1
    a[-1, :n] = h
    res = milp(c, constraints=LinearConstraint(a, -np.inf, np.r_[np.zeros(m), budget]),
               bounds=Bounds(0, 1), integrality=np.ones(n + m))
    plan = [p for p, x in zip(projects, res.x[:n], strict=True) if x > 0.5]
    return plan, sum(w for k, w in lines.items() if any(covers(p, k) for p in plan))


lines = s3["lines"]
plan, got = best(lines, BUDGET)
for p in plan:
    shown = ", ".join(k for k in lines if covers(p, k) and k != "python")
    print(f"B{p['book']:>2} ch.{p['chapter']:>2} {p['title'][:30]:30} {shown}")
share = got / sum(lines.values())
print(f"{len(plan)} projects, {BUDGET} hours; weight covered {share:.0%} of the role's")
