"""Exercise 6: the gap between promised and real returns with 20, 200 and 1,000 candidates."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import numpy as np  # noqa: E402
import pendpix  # noqa: E402
import plan  # noqa: E402
import torch  # noqa: E402
from lab.rl_control import swing  # noqa: E402
from models import trained_world  # noqa: E402

world = trained_world("stochastic")
d = pendpix.record(n=10, seed=3)
for n in (20, 200, 1000):
    g, gaps, real = torch.Generator().manual_seed(0), [], []
    for e in range(10):
        for t in range(0, 100, 10):
            torques, promised = plan.best(world, d["pictures"][e, t:t + 2], g,
                                          candidates=n, top=max(2, n // 10))
            state, total = d["states"][e, t + 1].astype(float), 0.0
            for torque in torques:
                state, reward = swing(state, torque)
                total += reward
            gaps.append(promised - total)
            real.append(total)
    print(f"{n:4d} candidates: real return {np.mean(real):6.1f}, "
          f"promised minus real {np.mean(gaps):+.1f}")
