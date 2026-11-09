import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from grid import run  # noqa: E402

print("d_ff/d   d  non-embedding  all parameters   val, seeds 1 to 3      mean   range")
for ff_mult, d in ((2, 78), (4, 64), (8, 50)):
    runs = [run(seed, d=d, ff_mult=ff_mult) for seed in (1, 2, 3)]
    vals = [r["val"] for r in runs]
    print(f"{ff_mult:6d} {d:3d} {runs[0]['non_embedding']:14,} {runs[0]['parameters']:15,}   "
          + "  ".join(f"{v:.3f}" for v in vals) + f"   {statistics.mean(vals):.3f}  {max(vals) - min(vals):.3f}")
