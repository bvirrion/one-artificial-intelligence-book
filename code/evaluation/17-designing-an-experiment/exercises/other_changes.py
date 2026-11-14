"""Exercise 5: the other two changes, each alone on the old recipe, paired over seeds 0-9;
and both together, which is the control of s03."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.evalstats import paired_diff  # noqa: E402
from recipe import OLD, cost, runs  # noqa: E402

seeds = range(10)
base = runs(OLD, seeds)
for name, change in [("batch 32", {"batch": 32}), ("epochs 40", {"epochs": 40}),
                     ("both", {"batch": 32, "epochs": 40})]:
    cfg = {**OLD, **change}
    iv = paired_diff(runs(cfg, seeds), base).interval
    print(f"{name:<10} steps {cost(cfg):>5}  vs old {100 * iv.estimate:+.2f} "
          f"[{100 * iv.low:+.2f}, {100 * iv.high:+.2f}] points")
