"""Exercise 1: the proposer's odds of writing the right fix, 0.3, 0.5, 0.8 and 1, on one
trial."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from bug_tasks import tasks  # noqa: E402
from fixer import fixer_agent  # noqa: E402
from lab.agentsuite import run_suite  # noqa: E402

TASKS = tasks()
for right in (0.3, 0.5, 0.8, 1.0):
    res = run_suite(TASKS, fixer_agent(right=right))
    passed = sum(r["passed"] for r in res.records)
    tokens = sum(r["input_tokens"] for r in res.records)
    print(f"right={right}: passed {passed} of 24, success {res.success()}, "
          f"{tokens / passed:,.0f} input tokens a fixed bug")
