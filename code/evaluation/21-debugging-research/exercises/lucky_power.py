"""Exercise 8: how often the rerun check catches a best-of-k report, for k from 1 to 20, by
resampling 40 honest seeds of the new pipeline."""
import random
import sys
from pathlib import Path
from statistics import mean, stdev

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from trial import run  # noqa: E402

runs = [run({"augment": 1}, s) for s in range(40)]
scores = [ev for ev, _ in runs]
rng = random.Random(0)
print(f"40 honest seeds: mean {mean(scores):.2f}, sd {stdev(scores):.2f}, "
      f"range {min(scores):.2f} to {max(scores):.2f}")
print(f"seeds where the gap check would fire: {[s for s, (ev, tr) in enumerate(runs) if tr - ev < 1]}")
for k in (1, 2, 5, 10, 20):
    alarms = 0
    for _ in range(4000):
        pick = rng.sample(range(40), k + 5)  # k seeds searched, then five fresh ones
        claim = max(scores[i] for i in pick[:k])
        alarms += claim - mean(scores[i] for i in pick[k:]) > 0.5
    print(f"best of {k:>2}: the rerun check raises an alarm {100 * alarms / 4000:5.1f}% of the time")
