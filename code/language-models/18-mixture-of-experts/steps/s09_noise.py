import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from moe import MOE, run  # noqa: E402


def effective(shares):
    return 2 ** -sum(s * math.log2(s) for s in shares if s > 0)


runs = {"no balancing": {**MOE, "aux_coef": 0.0},
        "router noise, std 1": {**MOE, "aux_coef": 0.0, "noise": 1.0},
        "balancing loss 0.01": MOE}
marks = (0, 25, 50, 100, 500, 1499)
steps = " ".join(f"{s:5d}" for s in marks)
print(f"layer 2, effective experts at step {steps}     val")
for label, spec in runs.items():
    r = run(1, **spec)
    at = [effective(r["load"][r["steps"].index(s)][1]) for s in marks]
    print(f"{label:33s} " + " ".join(f"{v:5.1f}" for v in at) + f"   {r['val']:.3f}")
