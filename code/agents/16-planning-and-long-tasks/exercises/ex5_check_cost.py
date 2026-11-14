"""Exercise 5: what a check costs and buys: steps spent for each right run, at error 0.05,
41 steps, replanning; 400 runs a cell."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from runner import run  # noqa: E402
from world import World  # noqa: E402

base = [run(World(13, seed=s, error=0.05), 400, replan=True) for s in range(400)]
print(f"no check: right {sum(r['right'] for r in base)}, "
      f"{sum(r['steps'] for r in base) / sum(r['right'] for r in base):.1f} steps a right run")
for cost in (0.1, 0.5, 1.0):
    for recall in (0.5, 0.9, 1.0):
        runs = [run(World(13, seed=s, error=0.05), 400, replan=True, verify=(recall, cost),
                    seed=s) for s in range(400)]
        right = sum(r["right"] for r in runs)
        print(f"cost {cost:3} recall {recall:3}: right {right:3}, "
              f"{sum(r['steps'] for r in runs) / right:6.1f} steps a right run")
