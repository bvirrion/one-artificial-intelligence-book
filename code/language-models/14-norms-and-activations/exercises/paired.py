"""Exercise 7: each change's gain seed by seed, and the standard error of the gain unpaired and paired."""
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from variants import VARIANTS, run  # noqa: E402

SEEDS = (1, 2, 3)
base = [run("gpt", seed)["val"] for seed in SEEDS]
print("variant        gain   differences seed by seed    unpaired se   paired se")
for variant in VARIANTS[1:]:
    vals = [run(variant, seed)["val"] for seed in SEEDS]
    diffs = [b - v for b, v in zip(base, vals, strict=True)]
    unpaired = math.sqrt(statistics.variance(base) / 3 + statistics.variance(vals) / 3)
    paired = statistics.stdev(diffs) / math.sqrt(3)
    print(f"{variant:12s} {statistics.mean(diffs):+.4f}  " + "  ".join(f"{d:+.4f}" for d in diffs)
          + f"   {unpaired:11.4f} {paired:11.4f}")
