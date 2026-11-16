"""Exercise: the weight of the physics-informed penalty. Ten observations in 5 time units as
in s10; weights 0, 0.1, 1 and 10. Error from 5 to 30, energy at 30, and the data loss."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import odes  # noqa: E402
import torch  # noqa: E402

rng = np.random.default_rng(10)
times = torch.tensor(np.sort(np.r_[0, rng.uniform(0, 5, 9)]), dtype=torch.float32)
z0 = torch.tensor([1.0, 0.0])
obs = odes.observe(odes.oscillator, times, z0, 0.02, rng)
grid = torch.cat([times[:1], torch.linspace(5, 30, 101)])
with torch.no_grad():
    truth = odes.integrate(odes.oscillator, z0, grid, 0.01)[1:]
points = torch.tensor(np.random.default_rng(1).uniform(-1.2, 1.2, (400, 2)),
                      dtype=torch.float32)
for weight in (0.0, 0.1, 1.0, 10.0):
    torch.manual_seed(0)
    field = odes.Field()
    odes.fit(field, times, obs, 0.25, steps=800,
             extra=lambda f, w=weight: w * torch.relu((points * f(points)).sum(-1)).mean())
    with torch.no_grad():
        fitted = odes.integrate(field, obs[0], times, 0.25)
        pred = odes.integrate(field, obs[0], grid, 0.25)[1:]
    print(f"weight {weight:4.1f}: data loss {float(((fitted - obs) ** 2).mean()):.5f}, error "
          f"from 5 to 30 {float((pred - truth).pow(2).mean().sqrt()):.3f}, energy at 30 "
          f"{float(0.5 * pred[-1].pow(2).sum()):.3f}")
