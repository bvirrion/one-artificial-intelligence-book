import numpy as np
from lab.scaling import GridPoint, run_data
from scipy.optimize import least_squares

# G3's fresh curve: the whole train split at seven lengths, read between them linearly in log D
FRESH = np.array([2**16, 2**17, 2**18, 2**19, 2**20, 2**21, 2**22])
curve = np.array([run_data(GridPoint.tier("G3", int(D)), {})["held_out"] for D in FRESH])
print("fresh G3: " + ", ".join(f"{L:.3f}" for L in curve) + " at 2^16 to 2^22 tokens")


def worth(held_out: float) -> float:
    """The fresh tokens a G3 run needs to reach this loss: the curve read backwards."""
    return float(np.exp(np.interp(held_out, curve[::-1], np.log(FRESH[::-1]))))


U = np.array([2**15, 2**16, 2**17, 2**18, 2**19])
held = np.array([run_data(GridPoint.tier("G3", 2**20), {"unique": int(u)})["held_out"] for u in U])
D_eff = np.array([worth(h) for h in held])
R = 2**20 / U - 1  # repetitions beyond the first pass
fit = least_squares(lambda s: np.log(U + U * s[0] * (1 - np.exp(-R / s[0]))) - np.log(D_eff), (10.0,),
                    bounds=(0.01, 1e3))
R_star = fit.x[0]
print(f"{'unique':>8s}{'repeats':>9s}{'held-out':>10s}{'worth':>10s}{'per token':>11s}{'Muennighoff':>13s}")
for u, r, h, w in zip(U, R, held, D_eff, strict=True):
    eq5 = u + u * R_star * (1 - np.exp(-r / R_star))
    print(f"{u:8,}{r:9.0f}{h:10.4f}{w:10,.0f}{w / 2**20:11.3f}{eq5:13,.0f}")
print(f"fitted R* = {R_star:.2f} repetitions (Muennighoff et al.: 15.4, at 10M-9B parameters)")
