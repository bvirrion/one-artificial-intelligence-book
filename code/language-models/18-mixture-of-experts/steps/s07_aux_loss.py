import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from moe import MOE, run  # noqa: E402


def effective(shares):
    return 2 ** -sum(s * math.log2(s) for s in shares if s > 0)


print("coefficient   val    effective experts      worst share after step 500   loss term")
print("                     layer 1   layer 2      layer 1   layer 2           at the end")
for coef in (0.0, 0.001, 0.01, 0.1, 1.0, 10.0):
    r = run(1, **{**MOE, "aux_coef": coef})
    late = [load for step, load in zip(r["steps"], r["load"], strict=True) if step >= 500]
    eff = [effective(r["load"][-1][layer]) for layer in (0, 1)]
    worst = [max(max(load[layer]) for load in late) for layer in (0, 1)]
    print(f"{coef:11g}  {r['val']:.3f}  {eff[0]:8.1f}  {eff[1]:8.1f}  {worst[0]:12.1%}"
          f"  {worst[1]:8.1%}  {r['aux'][-1]:18.4f}")
