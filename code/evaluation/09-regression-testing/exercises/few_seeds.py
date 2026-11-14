"""Exercise 5: the tolerance of chapter 9's sampled gate computed from 3, 5 or 10 runs of B
instead of 21, and the false-alarm rate each tolerance gives on all 420 pairs of B's runs."""
import random
import sys
from itertools import permutations
from pathlib import Path
from statistics import mean, median, stdev

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from gate import sampled  # noqa: E402

b = [mean(sampled("B", s)) for s in range(21)]
null = [b[j] - b[i] for i, j in permutations(range(21), 2)]
rng = random.Random(0)
print("runs  tolerance: median  10% to 90%   false alarms: median  worst 10%")
for k in (3, 5, 10, 21):
    tols = sorted(1.645 * 2**0.5 * stdev(rng.sample(b, k)) for _ in range(500))
    alarms = sorted(mean(d < -t for d in null) for t in tols)
    print(f"{k:>4}  {median(tols):>17.3f}  {tols[50]:.3f} to {tols[449]:.3f}  "
          f"{median(alarms):>20.3f}  {alarms[449]:>9.3f}")
