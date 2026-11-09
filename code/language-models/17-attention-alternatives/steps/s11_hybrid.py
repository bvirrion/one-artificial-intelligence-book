import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from alt import CFG, STEPS, run  # noqa: E402

d = CFG.d
memory = {"attention": lambda T: 2 * 2 * d * T * 4,  # float32 bytes kept when generating
          "selective": lambda T: 2 * d * 8 * 4,
          "hybrid": lambda T: 2 * d * T * 4 + d * 8 * 4}
print("mixer       val, seeds 1 to 3      mean   laptop ms/step   bytes kept at 1,024")
for kind in ("attention", "selective", "hybrid"):
    runs = [run(seed, kind) for seed in (1, 2, 3)]
    vals = [r["val"] for r in runs]
    ms = statistics.median(1000 * r["seconds"] / STEPS for r in runs)
    print(f"{kind:10s}  " + "  ".join(f"{v:.3f}" for v in vals)
          + f"   {statistics.mean(vals):.3f} {ms:16.1f} {memory[kind](1024):21,}")
