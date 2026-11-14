"""Exercise 7: is a good initialisation good for both recipes? Each init seed's mean over
ten orders, for the recipe and for its control, and their correlation."""
import sys
from pathlib import Path
from statistics import correlation, mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from digits import CONTROL, RECIPE, acc, runs  # noqa: E402

seeds = [(i, o) for i in range(10) for o in range(10)]
means = {}
for name, cfg in (("recipe", RECIPE), ("control", CONTROL)):
    grid = dict(zip(seeds, (100 * acc(b) for b in runs(cfg, seeds)), strict=True))
    means[name] = [mean(grid[i, o] for o in range(10)) for i in range(10)]
    print(f"{name:<8}" + " ".join(f"{m:6.2f}" for m in means[name]))
print(f"correlation of the init means: {correlation(means['recipe'], means['control']):+.2f}")
best = max(range(10), key=lambda i: means["recipe"][i])
rank = sorted(range(10), key=lambda i: -means["control"][i]).index(best) + 1
print(f"the recipe's best init, {best}, ranks {rank} of 10 for the control")
