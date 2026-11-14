"""Exercise 4: the colleague's comparison, one run of each recipe, made 100 ways: every seed
of the old recipe against every seed of the new one, over seeds 0-9."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from recipe import NEW, OLD, runs  # noqa: E402

old, new = runs(OLD, range(10)), runs(NEW, range(10))
gains = sorted(round(100 * (b - a), 2) for a in old for b in new)
print(f"100 single-run comparisons: gain from {gains[0]:+.2f} to {gains[-1]:+.2f} points")
print(f"at least +2.0 points: {sum(g >= 2.0 for g in gains)} of 100")
print(f"same seed only: {[round(100 * (b - a), 2) for a, b in zip(old, new, strict=True)]}")
