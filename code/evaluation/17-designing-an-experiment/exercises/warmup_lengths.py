"""Exercise 6: what s10 did not test, at the cheap length of s07 (10 epochs): warm-ups of
25 to 300 steps against none, paired over seeds 0-9."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.evalstats import paired_diff  # noqa: E402
from recipe import NEW, cost, runs  # noqa: E402

base = {**NEW, "epochs": 10, "warmup": 0}
control = runs(base, range(10))
print(f"run length {cost(base)} steps")
for w in (25, 50, 100, 200, 300):
    iv = paired_diff(runs({**base, "warmup": w}, range(10)), control).interval
    print(f"warm-up {w:>3}: {100 * iv.estimate:+.2f} "
          f"[{100 * iv.low:+.2f}, {100 * iv.high:+.2f}] points")
