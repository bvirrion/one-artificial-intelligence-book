"""Stage 1, the record: two public runs as their reports state them, loaded into the model,
and the acceptance test the project must pass at the end, written before anything else."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import costmodel as cm  # noqa: E402

record = cm.runs()
for r in record.values():
    kind = "mixture of experts" if r.active < r.params else "dense"
    stated = f"{r.stated_flop:.1e} FLOP stated" if r.stated_flop else "no FLOP stated"
    print(f"{r.name}: {r.params / 1e9:.0f}B parameters, {kind}, {r.active / 1e9:.0f}B active")
    print(f"  {r.tokens / 1e12:.1f}T tokens; {r.gpu_hours / 1e6:.3f}M GPU-hours; {stated}")
for s in cm.load("run_stages.csv"):
    print(f"  {s['run']:12} {s['stage']:18} {float(s['gpu_hours']) / 1e3:7,.0f}K GPU-hours")
print("acceptance test, to pass at the end:")
for check in ("DeepSeek-V3: $5.576M at $2 a GPU-hour", "Llama 3.1 405B: 3.8e25 FLOP",
              "no run above peak"):
    print(f"  {check}")
