"""Exercise 2: the suite's default budget for repository tasks against the chapter's."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from bug_tasks import tasks  # noqa: E402
from fixer import fixer_agent  # noqa: E402
from lab.agentsuite import REPO_BUDGET, Budget, run_suite  # noqa: E402

for budget in (REPO_BUDGET, Budget(steps=30), Budget(steps=60)):
    res = run_suite(tasks(budget=budget), fixer_agent())
    stops = sum(r["stop"] != "answer" for r in res.records)
    print(f"{budget.steps:2} steps: passed {sum(r['passed'] for r in res.records)} of 24, "
          f"{stops} trials stopped by the budget")
