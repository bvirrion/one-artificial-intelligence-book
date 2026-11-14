"""Exercise 3: plan once against replanning, as the world changes faster; 400 runs of 41 steps."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from runner import run  # noqa: E402
from world import World  # noqa: E402

for drift in (0.0, 0.01, 0.03, 0.1):
    for replan in (False, True):
        runs = [run(World(13, seed=s, drift=drift), 400, replan=replan) for s in range(400)]
        print(f"drift {drift:4}  replan {replan!s:5}: right {sum(r['right'] for r in runs):3}"
              f" of 400, {sum(r['steps'] for r in runs) / 400:5.1f} steps")
