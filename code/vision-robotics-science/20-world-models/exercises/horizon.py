"""Exercise 4 and the weekend problem: the planner's swing-up return with horizons of 3, 5,
10, 15, 25 and 40 steps, and the model's error at each of those distances."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import metrics  # noqa: E402
import numpy as np  # noqa: E402
import pendpix  # noqa: E402
import plan  # noqa: E402
from ahead import ahead  # noqa: E402
from models import trained_world  # noqa: E402

world = trained_world("stochastic")
predicted, true = ahead(world, pendpix.record(n=20, seed=1), k=40)
for h in (3, 5, 10, 15, 25, 40):
    returns = plan.swing_up(world, horizon=h)
    err = metrics.error(predicted[:, h - 1], true[:, h - 1])
    print(f"horizon {h:2d}: error {h} steps ahead {err:.4f}, swing-up return "
          f"{np.mean(returns):7.1f} (worst {min(returns):.1f})")
