import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from attn import CFG, run  # noqa: E402

print("window   reach back   val, seeds 1 to 3      mean   range")
for window in (4, 8, 16, None):
    vals = [run(seed, groups=4, window=window)["val"] for seed in (1, 2, 3)]
    reach = min(CFG.layers * ((window or CFG.block_size) - 1), CFG.block_size - 1)
    print(f"{window or 'full':>6} {reach:12d}   " + "  ".join(f"{v:.3f}" for v in vals)
          + f"   {statistics.mean(vals):.3f}  {max(vals) - min(vals):.3f}")
