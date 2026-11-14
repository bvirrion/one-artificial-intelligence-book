"""Tasks fixed and input tokens a fixed bug against the attempts the agent allows itself, one
trial a task, seed 0; the step budget is six steps an attempt and two more."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from bug_tasks import tasks  # noqa: E402
from fixer import fixer_agent  # noqa: E402
from lab.agentsuite import Budget, run_suite  # noqa: E402

OUT = HERE.parents[2] / "figdata/agents" / HERE.name

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "attempts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["attempts", "passed", "tokens_per_fix"])
        for attempts in (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20):
            res = run_suite(tasks(Budget(steps=6 * attempts + 2)),
                            fixer_agent(attempts=attempts))
            passed = sum(r["passed"] for r in res.records)
            tokens = sum(r["input_tokens"] for r in res.records)
            w.writerow([attempts, passed, round(tokens / passed) if passed else ""])
