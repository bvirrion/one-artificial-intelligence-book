"""Exercise 3: two bugs a task, as the suite of Book 11 builds them: 12 tasks."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from fixer import fixer_agent  # noqa: E402
from lab import toyrepo  # noqa: E402
from lab.agentsuite import Budget, repo_task, run_suite  # noqa: E402

BUGS = [b.id for b in toyrepo.BUGS]
for attempts in (10, 20):
    pairs = [repo_task(f"{a}+{b}", [a, b], budget=Budget(steps=6 * attempts + 2))
             for a, b in zip(BUGS[::2], BUGS[1::2], strict=True)]
    res = run_suite(pairs, fixer_agent(attempts=attempts))
    print(f"attempts={attempts}: passed {sum(r['passed'] for r in res.records)} of 12, "
          f"partial {res.partial():.3f}, "
          f"{res.cost()['input_tokens']:,.0f} input tokens a task")
