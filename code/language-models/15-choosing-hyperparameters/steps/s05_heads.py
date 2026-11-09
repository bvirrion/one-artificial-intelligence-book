import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from grid import STEPS, run  # noqa: E402

print("heads  head width   val, seeds 1 to 3      mean   range  laptop ms per step")
for heads in (1, 2, 4, 8):
    runs = [run(seed, heads=heads) for seed in (1, 2, 3)]
    vals = [r["val"] for r in runs]
    ms = statistics.median(1000 * r["seconds"] / STEPS for r in runs)
    print(f"{heads:5d} {64 // heads:11d}   " + "  ".join(f"{v:.3f}" for v in vals)
          + f"   {statistics.mean(vals):.3f}  {max(vals) - min(vals):.3f} {ms:12.1f}")
