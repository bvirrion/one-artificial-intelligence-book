"""Exercise 8: predict G3 on 4,194,304 tokens from 524,288 unique ones (8 passes) with the fitted R*, then run it."""
import numpy as np
from lab.scaling import GridPoint, run_data

R_STAR = float(open("../outputs/s03_factor.txt").read().split("fitted R* = ")[1].split()[0])
FRESH = np.array([2**18, 2**19, 2**20, 2**21, 2**22])
curve = np.array([run_data(GridPoint.tier("G3", int(D)), {})["held_out"] for D in FRESH])
U, D = 2**19, 2**22
D_eff = U + U * R_STAR * (1 - np.exp(-(D / U - 1) / R_STAR))
predicted = float(np.interp(np.log(D_eff), np.log(FRESH), curve))
measured = run_data(GridPoint.tier("G3", D), {"unique": U})["held_out"]
print(f"R* {R_STAR:.2f}: {D / U:.0f} passes worth {D_eff:,.0f} fresh tokens; predicted {predicted:.4f}, "
      f"measured {measured:.4f}, fresh {curve[-1]:.4f}")
