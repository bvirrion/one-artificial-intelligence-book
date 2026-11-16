"""Weekend problem: the carpet log and its least-squares fit, then the range trade-off, success
on the robot against the width of the randomised ranges (from the cached policies: slow on a
fresh checkout, which must train them)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

# Part 1: the rod hangs at the bottom (sin = 0) and is spun by hand, with no torque; the
# deceleration is logged at six speeds. Carpet: friction 0.9, damping 0.6 (as accelerations).
rng = np.random.default_rng(18)
speed = np.array([-6.0, -4.0, -2.0, 2.0, 4.0, 6.0])
accel = (-0.9 * np.sign(speed) - 0.6 * speed + rng.normal(0, 0.1, 6)).round(2)
print("log: " + ", ".join(f"({w:+.0f}, {a:+.2f})" for w, a in zip(speed, accel, strict=True)))
X = np.stack([-np.sign(speed), -speed], 1)
(d, c), *_ = np.linalg.lstsq(X, accel, rcond=None)
print(f"fit: friction {d:.3f}, damping {c:.3f} (as accelerations); for a rod of 1.15 kg "
      f"{d * 1.15 / 3:.3f} N m and {c * 1.15 / 3:.3f} N m s/rad")

if "--fit-only" in sys.argv:
    sys.exit()
import pair  # noqa: E402
import sac  # noqa: E402
from randomise import ranges  # noqa: E402
from robot import real  # noqa: E402
from trials import success  # noqa: E402

for width in (0, 0.25, 0.5, 0.75, 1, 1.5, 2.5):
    seeds = range(5 if width in (0, 1) else 3)
    rows = [(success(p, pair.sim()), success(p, real()))
            for p in (sac.trained(ranges(width) if width else {}, seed=s) for s in seeds)]
    sim, rob = (np.mean(x) for x in zip(*rows, strict=True))
    print(f"width {width:4.2f}: sim {sim:.2f}, robot {rob:.2f}, robot by seed "
          + " ".join(f"{r:.2f}" for _, r in rows))
