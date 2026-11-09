import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from moe import MOE, run  # noqa: E402


def effective(shares):
    """2 to the entropy of the shares: 16 when even, 1 when one expert takes all."""
    return 2 ** -sum(s * math.log2(s) for s in shares if s > 0)


runs = {"no balancing": {**MOE, "aux_coef": 0.0}, "balancing loss 0.01": MOE}
marks = (0, 25, 50, 100, 250, 500, 1000, 1499)
print(f"{'effective experts at step':28s} " + " ".join(f"{s:5d}" for s in marks))
for label, spec in runs.items():
    r = run(1, **spec)
    for layer in (0, 1):
        at = [effective(r["load"][r["steps"].index(s)][layer]) for s in marks]
        name = f"{label}, layer {layer + 1}"
        print(f"{name:28s} " + " ".join(f"{v:5.1f}" for v in at))
    print(f"{'':28s} val {r['val']:.3f}")
