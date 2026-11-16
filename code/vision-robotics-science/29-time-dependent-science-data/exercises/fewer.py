"""Exercise: the learned field and the learned flux of s11 with 10 observations instead of
30, and with noise 0.1 instead of 0.02. Mass made by t=50 from the start (0.2, 3.0)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import odes  # noqa: E402
import torch  # noqa: E402

start = torch.tensor([[0.2, 3.0]])
for count, noise in ((30, 0.02), (10, 0.02), (30, 0.1)):
    rng = np.random.default_rng(11)
    times = torch.tensor(np.sort(np.r_[0, rng.uniform(0, 10, count - 1)]),
                         dtype=torch.float32)
    obs = odes.observe(odes.two_species, times, torch.tensor([2.0, 0.5]), noise, rng)
    made = []
    for model in (odes.Field, odes.Flux):
        torch.manual_seed(0)
        m = model()
        odes.fit(m, times, obs, 0.25, steps=800)
        with torch.no_grad():
            end = odes.integrate(m, start, torch.linspace(0, 50, 101), 0.25)[-1]
        made.append(float(end.sum() - start.sum()))
    print(f"{count} observations, noise {noise}: mass made, field {made[0]:+.3f}, "
          f"flux {made[1]:+.3f}")
