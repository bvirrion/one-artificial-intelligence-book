import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from grid import STEPS, run  # noqa: E402

print("  d   N  non-embedding  all parameters   val, seeds 1 to 3      mean   laptop ms per step")
for d, layers in ((96, 1), (64, 2), (48, 4), (32, 8)):
    runs = [run(seed, d=d, layers=layers) for seed in (1, 2, 3)]
    vals = [r["val"] for r in runs]
    ms = statistics.median(1000 * r["seconds"] / STEPS for r in runs)
    print(f"{d:3d} {layers:3d} {runs[0]['non_embedding']:14,} {runs[0]['parameters']:15,}   "
          + "  ".join(f"{v:.3f}" for v in vals) + f"   {statistics.mean(vals):.3f} {ms:12.1f}")
