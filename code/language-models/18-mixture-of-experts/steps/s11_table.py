import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from moe import MOE, run  # noqa: E402
from probes import frozen  # noqa: E402

rows = [("dense, hidden 256", 32_768, lambda s: run(s, ff_mult=4)),
        ("16 experts of 128, top-2", 33_792, lambda s: run(s, **MOE)),
        ("  without balancing", 33_792, lambda s: run(s, **{**MOE, "aux_coef": 0.0})),
        ("  router frozen at start", 33_792, frozen),
        ("dense, hidden 2048", 262_144, lambda s: run(s, ff_mult=32))]
print("feed-forward               parameters  multiply-adds   val, seeds 1 to 3      mean"
      "   laptop ms")
for label, work, get in rows:
    runs = [get(seed) for seed in (1, 2, 3)]
    vals = [r["val"] for r in runs]
    ms = statistics.median(1000 * r["seconds"] / 1500 for r in runs)
    seeds, size = "  ".join(f"{v:.3f}" for v in vals), runs[0]["parameters"]
    print(f"{label:26s} {size:10,}  {work:13,}   {seeds}   {statistics.mean(vals):.3f}"
          f"   {ms:7.1f}")
