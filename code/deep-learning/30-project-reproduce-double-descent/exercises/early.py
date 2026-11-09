"""Exercise 5: early stopping chosen with the test set, from the runs in the lab cache.
For each width, the mean test error of five seeds at every checkpoint, its lowest value
and the step of it, against the value at the end of training."""
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s03_network import CHECKS, run  # noqa: E402
from s04_squared import WIDTHS  # noqa: E402

print("width   at 6,000 steps   lowest over the checkpoints, at step")
for w in WIDTHS:
    runs = [run(w, kind="mse", seed=s) for s in range(5)]
    means = {step: statistics.mean(r[step]["test_error"] for r in runs) for step in CHECKS}
    best = min(means, key=means.get)
    print(f"{w:5d}{means[6_000]:17.3f}{means[best]:19.3f}, {best:5,d}")
