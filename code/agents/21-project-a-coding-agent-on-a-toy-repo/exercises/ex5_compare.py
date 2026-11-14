"""Exercise 5: is a proposer right 80 % of the time better than one right 50 %? Three trials
a task, compared task by task; then the same question on one trial."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from bug_tasks import tasks  # noqa: E402
from fixer import fixer_agent  # noqa: E402
from lab.agentsuite import run_suite  # noqa: E402

TASKS = tasks()
for trials in (3, 1):
    a = run_suite(TASKS, fixer_agent("right 0.5"), trials=trials)
    b = run_suite(TASKS, fixer_agent("right 0.8", right=0.8), trials=trials)
    test = a.compare(b)
    print(f"{trials} trial(s): success {a.success()} against {b.success()}")
    print(f"  difference {test.interval.estimate:+.3f} "
          f"[{test.interval.low:+.3f}, {test.interval.high:+.3f}], p {test.p:.3f}")
