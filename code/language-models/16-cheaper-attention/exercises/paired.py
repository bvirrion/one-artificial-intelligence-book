"""Exercise 4: the loss each change adds to four-head attention, seed by seed, with unpaired and paired errors."""
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attn import run  # noqa: E402

SEEDS = (1, 2, 3)
base = [run(seed)["val"] for seed in SEEDS]
print("variant      change   differences seed by seed    unpaired se   paired se")
for name, groups, window in (("2 groups", 2, None), ("1 group", 1, None), ("window 4", 4, 4),
                             ("window 8", 4, 8), ("window 16", 4, 16)):
    vals = [run(seed, groups=groups, window=window)["val"] for seed in SEEDS]
    diffs = [v - b for b, v in zip(base, vals, strict=True)]
    unpaired = math.sqrt(statistics.variance(base) / 3 + statistics.variance(vals) / 3)
    paired = statistics.stdev(diffs) / math.sqrt(3)
    print(f"{name:10s} {statistics.mean(diffs):+.4f}  " + "  ".join(f"{d:+.4f}" for d in diffs)
          + f"   {unpaired:11.4f} {paired:11.4f}")
