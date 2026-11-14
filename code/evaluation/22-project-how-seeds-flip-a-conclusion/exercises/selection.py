"""Exercise 6: why the claim tuned on the test pool failed on addition. The rates each choice
picks, and each method's accuracy at them on the 20 seeds and on 10 fresh ones."""
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from flips import claim  # noqa: E402
from grid import SEEDS, run  # noqa: E402


def acc(task, m, lr, seeds):
    return mean(100 * run(task, m, lr, s)["test"].count("1") / 300 for s in seeds)


for by in ("validation", "test"):
    _, _, _, lr = claim("addition", by=by)
    for m in "AB":
        print(f"chosen on {by:<10} {m} at {lr[m]:g}: seeds 0-19 {acc('addition', m, lr[m], SEEDS):6.2f}"
              f", fresh seeds {acc('addition', m, lr[m], range(20, 30)):6.2f}")
