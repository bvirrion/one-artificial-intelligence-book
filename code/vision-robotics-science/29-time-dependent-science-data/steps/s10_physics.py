"""Ten observations in 5 time units. A physics-informed loss adds a penalty wherever the
learned field makes the energy (x^2 + v^2)/2 rise, at 400 points of the state space, since
a damped oscillator can only lose energy. Error from 5 to 30 and the energy at 30."""
import numpy as np
import odes
import torch

rng = np.random.default_rng(10)
times = torch.tensor(np.sort(np.r_[0, rng.uniform(0, 5, 9)]), dtype=torch.float32)
z0 = torch.tensor([1.0, 0.0])
obs = odes.observe(odes.oscillator, times, z0, 0.02, rng)
grid = torch.cat([times[:1], torch.linspace(5, 30, 101)])
with torch.no_grad():
    truth = odes.integrate(odes.oscillator, z0, grid, 0.01)[1:]
points = torch.tensor(np.random.default_rng(1).uniform(-1.2, 1.2, (400, 2)),
                      dtype=torch.float32)


def energy_rise(field):                # dE/dt = x x' + v v', penalised where positive
    return torch.relu((points * field(points)).sum(-1)).mean()


print(f"true energy at 30: {float(0.5 * truth[-1].pow(2).sum()):.3f}")
for weight in (0.0, 1.0):
    torch.manual_seed(0)
    field = odes.Field()
    penalty = (lambda f, w=weight: w * energy_rise(f)) if weight else None
    loss = odes.fit(field, times, obs, 0.25, steps=800, extra=penalty)
    with torch.no_grad():
        pred = odes.integrate(field, obs[0], grid, 0.25)[1:]
        error = float((pred - truth).pow(2).mean().sqrt())
        print(f"weight {weight}: loss {loss:.4f}, error from 5 to 30 {error:.3f}, energy at "
              f"30 {float(0.5 * pred[-1].pow(2).sum()):.3f}, mean rise "
              f"{float(energy_rise(field)):.5f}")
