"""The slip probability of the first move onto the ice, (1, 1) to the right at step 1, under the posterior of exact
inference, against alpha, beside the true 0.3; and the true return of the exact and fixed-dynamics policies."""
import numpy as np
from common import load, write_rows

ns = load("s08_fixed")
P, R, start, goal = ns["grid"](slip=0.3)
slip_rows, return_rows = [], []
for alpha in np.unique(np.r_[np.geomspace(0.05, 10, 41), 0.1, 0.3, 1.0, 3.0]):
    V, exact, dynamics = ns["inference"](P, R, 10, alpha)
    fixed = ns["soft_vi"](P, R, 10, alpha)[1]
    slip_rows.append([alpha, dynamics[1][ns["COLS"] + 1, 1, 2 * ns["COLS"] + 1]])
    return_rows.append([alpha, ns["evaluate"](P, R, exact, start), ns["evaluate"](P, R, fixed, start)])
write_rows("slip.csv", ["alpha", "posterior"], slip_rows)
write_rows("returns.csv", ["alpha", "exact", "fixed"], return_rows)
cross = [r[0] for r in return_rows if r[2] < r[1]]
print(f"posterior slip at alpha 1: {[r[1] for r in slip_rows if r[0] == 1.0][0]:.4f}; at 10: {slip_rows[-1][1]:.3f}")
print(f"fixed beats exact up to alpha {max(r[0] for r in return_rows if r[2] > r[1]):.3f}; exact ahead from "
      f"{min(cross):.3f}" if cross else "fixed ahead everywhere")


def ahead(alpha):
    """How far the fixed-dynamics policy's true return is above exact inference's."""
    exact, fixed = ns["inference"](P, R, 10, alpha)[1], ns["soft_vi"](P, R, 10, alpha)[1]
    return ns["evaluate"](P, R, fixed, start) - ns["evaluate"](P, R, exact, start)


lo, hi = max(r[0] for r in return_rows if r[2] > r[1]), min(cross)
for _ in range(40):
    mid = (lo * hi) ** 0.5
    lo, hi = (mid, hi) if ahead(mid) > 0 else (lo, mid)
print(f"the returns cross at alpha {lo:.3f}; the posterior slip is below 1e-30 up to alpha "
      f"{max(r[0] for r in slip_rows if r[1] < 1e-30):.3f}")
print(f"at alpha 0.05: exact {return_rows[0][1]:.3f}, fixed {return_rows[0][2]:.3f}")
