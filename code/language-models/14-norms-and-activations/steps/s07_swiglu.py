import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from variants import run  # noqa: E402

base = statistics.mean(run("gpt", seed)["val"] for seed in (1, 2, 3))
for variant in ("swiglu_wide", "swiglu"):
    runs = [run(variant, seed) for seed in (1, 2, 3)]
    vals = [r["val"] for r in runs]
    print(f"{variant:11s} val " + "  ".join(f"{v:.4f}" for v in vals) + f"   gain {base - statistics.mean(vals):+.4f}"
          f"   {runs[0]['parameters']:,} parameters")
