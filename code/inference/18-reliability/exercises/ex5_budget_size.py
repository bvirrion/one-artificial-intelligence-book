"""Exercise 5: step 7's retry budget at five sizes, no breaker: when does the fleet recover from the 1-s stall?"""
import runpy
from pathlib import Path

s07 = runpy.run_path(str(Path(__file__).parents[1] / "steps" / "s07_budget.py"), run_name="exercise")
for budget in (0.01, 0.1, 0.3, 0.5, 1.0):
    sent, good, wasted = s07["simulate"](budget=budget)
    ok = [s for s in range(61, 590) if good[s:s + 10].mean() >= 0.9 * s07["RATE"]]
    print(f"budget {budget:4.0%}: sent {sent[61:].mean():4.1f}/s, answered in time {good[61:].mean():4.1f}/s, "
          f"recovered {f'{ok[0] - 61} s after' if ok else 'never'}")
