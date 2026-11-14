"""Exercise 8: the verdicts if the budget had been smaller: every run cut at 1,000, 2,000 and
3,000 steps, and the criteria applied to what is left."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import criteria  # noqa: E402
import grokking  # noqa: E402

full = grokking.run
for budget in (1000, 2000, 3000, 5000):
    def cut(budget=budget, **change):
        log = full(**change)
        n = sum(1 for s in log["step"] if s <= budget)
        return {k: v[:n] for k, v in log.items()}
    criteria.run = cut
    said = {c.name: criteria.verdict(c.name)[0] for c in criteria.CLAIMS}
    print(f"budget {budget:>5}: " + "; ".join(f"{k} {v}" for k, v in said.items()))
criteria.run = full
