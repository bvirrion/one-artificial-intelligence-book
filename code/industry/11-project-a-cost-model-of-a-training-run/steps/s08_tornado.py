"""Stage 5, sensitivity: each input of the programme at its low and its high with the others
at base, for both runs; the inputs that move the total most come first."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import costmodel as cm  # noqa: E402

rng = cm.ranges()
for r in cm.runs().values():
    def total(x, hours=r.gpu_hours):
        return cm.programme_cost(x, hours) / 1e6
    print(f"{r.name}: programme ${total({k: v[1] for k, v in rng.items()}):.1f}M at base")
    for name, lo, hi in cm.tornado(total, rng):
        if lo != hi:                    # the inputs from the record with no range do not move
            print(f"  {name:15} ${lo:7.1f}M to ${hi:7.1f}M, swing ${hi - lo:6.1f}M")
