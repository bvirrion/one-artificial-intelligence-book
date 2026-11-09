import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from variants import run  # noqa: E402

base = statistics.mean(run("gpt", seed)["val"] for seed in (1, 2, 3))
runs = [run("swiglu_wide", seed) for seed in (1, 2, 3)]
vals = [r["val"] for r in runs]
print("SwiGLU at hidden 4d: val " + "  ".join(f"{v:.4f}" for v in vals))
print(f"mean {statistics.mean(vals):.4f} against the lab GPT's {base:.4f}: gain {base - statistics.mean(vals):.4f}")
print(f"parameters {runs[0]['parameters']:,} against {run('gpt', 1)['parameters']:,}")
