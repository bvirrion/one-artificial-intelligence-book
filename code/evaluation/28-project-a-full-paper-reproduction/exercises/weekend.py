"""Weekend problem: for each training fraction, the step at which held-out accuracy reaches
0.99, seed by seed, its mean with a 95% t interval, and the share of seeds that get there."""
import statistics
import sys
from pathlib import Path

from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from grokking import FRACTIONS, first, run  # noqa: E402

print("fraction  seeds at 0.99  steps                           mean  95% t interval")
for f in FRACTIONS:
    gen = [first(run(fraction=f, seed=s), "test") for s in range(5 if f == 0.3 else 3)]
    done = [g for g in gen if g is not None]
    line = f"{f:>8}  {len(done)} of {len(gen):<9}  {str(gen):<30}"
    if len(done) == len(gen):
        m, se = statistics.mean(done), statistics.stdev(done) / len(done) ** 0.5
        half = stats.t.ppf(0.975, len(done) - 1) * se
        line += f" {m:5.0f}  [{m - half:.0f}, {m + half:.0f}]"
    print(line.rstrip())
