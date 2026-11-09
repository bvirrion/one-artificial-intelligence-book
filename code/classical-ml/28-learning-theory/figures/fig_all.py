"""Figure data for chapter 28: failure rate against m, bounds against the exact need, growth functions."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
OUT = HERE.parents[2] / "figdata" / "classical-ml" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

from s01_threshold import THETA  # noqa: E402
from s09_growth import interval_labelings, rectangle_labelings, sauer  # noqa: E402
from s10_vc_bound import vc_bound  # noqa: E402


def save(name, rows, header, fmt="%.6g"):
    np.savetxt(OUT / name, rows, delimiter=",", header=header, comments="", fmt=fmt)


# failure rate of the threshold learner against m, 20000 runs per m, with (1 - eps)^m and exp(-eps m)
eps, delta, runs = 0.1, 0.05, 20000
rng = np.random.default_rng(0)
rows = []
for m in range(1, 61):
    x = rng.random((runs, m))
    learnt = np.where(x >= THETA, x, 1.0).min(1)
    rows.append((m, np.mean(learnt - THETA > eps), (1 - eps) ** m, np.exp(-eps * m)))
save("failure.csv", np.array(rows), "m,measured,exact,exponential")

# for thresholds: exact need against the VC bound (d = 1) and the finite-class bound for 2^64 rules
rows = []
for e in (0.2, 0.1, 0.05, 0.02, 0.01):
    rows.append((e, np.ceil(np.log(delta) / np.log(1 - e)), vc_bound(1, e, delta),
                 (64 * np.log(2) + np.log(1 / delta)) / e))
save("need.csv", np.array(rows), "eps,exact,vc,finite")

# growth functions: intervals (counted), rectangles on one random set (counted), Sauer's sums, 2^m
rng = np.random.default_rng(0)
rows = [(m, 2**m, interval_labelings(m), sauer(m, 2), rectangle_labelings(rng.random((m, 2))), sauer(m, 4))
        for m in range(1, 15)]
save("growth.csv", np.array(rows), "m,all,intervals,sauer2,rectangles,sauer4", fmt="%d")
print("written")
