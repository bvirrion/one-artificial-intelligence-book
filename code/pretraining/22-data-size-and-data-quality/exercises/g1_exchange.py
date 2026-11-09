"""Exercise 7: the exchange rate of each kind of junk at 30 % for G1, against G3's, on 1,048,576 tokens."""
import numpy as np
from lab.scaling import GridPoint, run_data

FRESH = np.array([2**18, 2**19, 2**20, 2**21, 2**22])
print(f"{'model':6s}{'junk':>8s}{'held-out':>10s}{'cost':>8s}{'worth':>11s}{'per clean token':>17s}")
for name in ("G1", "G3"):
    curve = np.array([run_data(GridPoint.tier(name, int(D)), {})["held_out"] for D in FRESH])
    for kind in ("random", "salad", "spam"):
        held = run_data(GridPoint.tier(name, 2**20), {"junk": kind, "share": 0.3})["held_out"]
        worth = float(np.exp(np.interp(held, curve[::-1], np.log(FRESH[::-1]))))
        print(f"{name:6s}{kind:>8s}{held:10.4f}{held - curve[2]:+8.4f}{worth:11,.0f}{worth / (0.7 * 2**20):17.3f}")
