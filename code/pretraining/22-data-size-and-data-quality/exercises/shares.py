"""Exercise 3: random-token junk at four shares, each priced in the clean tokens a fresh G3 run needs to match it."""
import numpy as np
from lab.scaling import GridPoint, run_data

FRESH = np.array([2**16, 2**17, 183_296, 2**18, 367_616, 2**19, 734_208, 2**20, 1_468_416, 2**21, 2_936_832, 2**22])
curve = np.array([run_data(GridPoint.tier("G3", int(D)), {})["held_out"] for D in FRESH])
print(f"{'share':>6s}{'held-out':>10s}{'worth':>10s}{'per clean token':>17s}")
for share in (0.15, 0.3, 0.45, 0.6):
    held = run_data(GridPoint.tier("G3", 2**20), {"junk": "random", "share": share})["held_out"]
    worth = float(np.exp(np.interp(held, curve[::-1], np.log(FRESH[::-1]))))
    print(f"{share:6.0%}{held:10.4f}{worth:10,.0f}{worth / ((1 - share) * 2**20):17.3f}")
