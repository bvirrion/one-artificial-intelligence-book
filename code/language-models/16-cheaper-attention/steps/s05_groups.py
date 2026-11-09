import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from attn import STEPS, run  # noqa: E402

print("groups  parameters   val, seeds 1 to 3      mean   range  laptop ms per step")
for groups in (4, 2, 1):
    runs = [run(seed, groups=groups) for seed in (1, 2, 3)]
    vals = [r["val"] for r in runs]
    ms = statistics.median(1000 * r["seconds"] / STEPS for r in runs)
    spread = max(vals) - min(vals)
    count = runs[0]["parameters"]
    print(f"{groups:6d} {count:11,}   " + "  ".join(f"{v:.3f}" for v in vals)
          + f"   {statistics.mean(vals):.3f}  {spread:.3f} {ms:12.1f}")
