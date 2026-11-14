"""Exercise 2: four subagents with step budgets of 3 to 10."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lead import Lead, trial  # noqa: E402
from researcher import Researcher  # noqa: E402
from team import make_web, questions, summary  # noqa: E402

web = make_web()
batch = questions(web, 100)
for steps in (3, 4, 5, 10):
    total = trial(web, batch, Lead(), parallel=True, steps=steps,
                  make=lambda steps=steps: Researcher(steps=steps))
    print(f"steps={steps:2}: {summary(total)}")
