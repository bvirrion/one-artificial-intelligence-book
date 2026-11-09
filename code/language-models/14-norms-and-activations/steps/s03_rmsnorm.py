import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from variants import run  # noqa: E402

for variant in ("gpt", "rmsnorm"):
    runs = [run(variant, seed) for seed in (1, 2, 3)]
    vals = [r["val"] for r in runs]
    ms = [1000 * r["seconds"] / 5000 for r in runs]
    print(f"{variant:8s} val " + "  ".join(f"{v:.4f}" for v in vals) + f"   mean {statistics.mean(vals):.4f}   "
          f"{runs[0]['parameters']:,} parameters   laptop ms per step {min(ms):.1f} to {max(ms):.1f}")
