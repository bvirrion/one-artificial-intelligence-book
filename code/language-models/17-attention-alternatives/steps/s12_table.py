import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from alt import CFG, MIXERS, STEPS, run  # noqa: E402
from copy_mixers import table  # noqa: E402

d, copies = CFG.d, table()
state = {"attention": 0, "ssm": d * 8, "selective": d * 8, "rwkv": 4 * d, "hybrid": d * 8}
cache = {"attention": 2, "ssm": 0, "selective": 0, "rwkv": 0, "hybrid": 1}  # attention
print("mixer      parameters  val mean  range  laptop ms  KiB at 1,024  copy 16 back")
for kind in MIXERS:
    runs = [run(seed, kind) for seed in (1, 2, 3)]
    vals = [r["val"] for r in runs]
    ms = statistics.median(1000 * r["seconds"] / STEPS for r in runs)
    kept = (cache[kind] * 2 * d * 1024 + (2 - cache[kind]) * state[kind]) * 4 / 1024
    mean, spread = statistics.mean(vals), max(vals) - min(vals)
    print(f"{kind:10s} {runs[0]['parameters']:10,} {mean:9.3f} {spread:6.3f} {ms:10.1f}"
          f" {kept:13.1f} {copies[kind]['16']:13.2f}")
