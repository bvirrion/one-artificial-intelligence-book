"""Exercise 4: depth against width at an equal count of all parameters, embeddings included, three seeds each."""
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid import run  # noqa: E402

print("  d   N  non-embedding  all parameters   val, seeds 1 to 3      mean")
for d, layers in ((80, 1), (64, 2), (48, 4)):
    runs = [run(seed, d=d, layers=layers) for seed in (1, 2, 3)]
    vals = [r["val"] for r in runs]
    print(f"{d:3d} {layers:3d} {runs[0]['non_embedding']:14,} {runs[0]['parameters']:15,}   "
          + "  ".join(f"{v:.3f}" for v in vals) + f"   {statistics.mean(vals):.3f}")
