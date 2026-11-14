"""The acceptance test. The plan passes if the lines it says it leaves uncovered are
exactly the lines it does not cover, its hours are within the budget, and no project in
it is redundant (every line it covers covered by another). The greedy plan, as a mutant,
must fail."""
import contextlib
import io
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
with contextlib.redirect_stdout(io.StringIO()):
    s5 = runpy.run_path(str(HERE / "s05_greedy.py"), run_name="import")
    s8 = runpy.run_path(str(HERE / "s08_plan.py"), run_name="import")
covers, lines, budget = s8["covers"], s8["lines"], s8["s7"]["stop"]


def accept(plan, listed, name):
    covered = {k for k in lines if any(covers(p, k) for p in plan)}
    uncovered = sorted(set(lines) - covered)
    hours = sum(int(p["pages"]) * 2 for p in plan)
    extra = s5["redundant"](plan, [k for k in lines if k != "python"])
    checks = {"uncovered lines listed": sorted(listed) == uncovered,
              f"hours within {budget}": hours <= budget, "no redundant project": not extra}
    for check, ok in checks.items():
        print(f"{name:8} {check:30} {'PASS' if ok else 'FAIL'}")
    print(f"{name:8} {len(covered)} of {len(lines)} lines in {hours} hours")
    return all(checks.values())


ok_plan = accept(s8["plan"], s8["uncovered"], "plan")
ok_greedy = accept(*s5["greedy"](lines), "greedy")
print(f"verdict: plan {'accepted' if ok_plan else 'rejected'}, greedy mutant "
      f"{'accepted' if ok_greedy else 'rejected'}")
