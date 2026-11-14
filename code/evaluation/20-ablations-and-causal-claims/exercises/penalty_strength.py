"""Exercise 6: how much removing smoothing costs as the confidence penalty grows."""
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from ablate import recipe, runs  # noqa: E402
from lab.evalstats import paired_diff  # noqa: E402

print(f"{'penalty':>8}{'both':>8}{'drop without smoothing':>24}")
for beta in (0.0, 0.1, 0.3, 0.5, 1.0):
    both = runs(recipe(penalty=beta))
    iv = paired_diff(both, runs(recipe(penalty=beta, smooth=0))).interval
    print(f"{beta:>8}{mean(both):>8.2f}{iv.estimate:>+10.2f} [{iv.low:+.2f}, {iv.high:+.2f}]")
