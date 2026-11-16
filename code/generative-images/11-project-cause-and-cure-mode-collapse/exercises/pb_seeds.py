"""Weekend problem: per-seed gains of each fix over no fix, and the seeds a claim would need
by the paired normal test of lab.evalstats, alone and corrected for seven fixes."""
import statistics

import _path  # noqa: F401
from lab.evalstats import items_for_power
from s03_collapse import cached
from s05_fixes import FIXES

base = [m for m, _ in cached("s03_collapse.py", {"small": {}})["small"]]
for name, runs in cached("s05_fixes.py", FIXES).items():
    d = [m - b for (m, _), b in zip(runs, base, strict=True)]
    gains = " ".join(f"{x:+3d}" for x in d)
    print(f"{name:18s} gains {gains}  mean {statistics.mean(d):+5.1f}"
          f"  sd {statistics.stdev(d):5.2f}")
d = [m - b for (m, _), b in zip(cached("s05_fixes.py", FIXES)["R1, 0.1"], base, strict=True)]
sd = statistics.stdev(d)
for delta in (1.0, 5.0):
    for alpha in (0.05, 0.05 / 7):
        print(f"R1: seeds for a gain of {delta:.0f} at alpha {alpha:.4f}:",
              items_for_power(sd, delta, power=0.8, alpha=alpha))
