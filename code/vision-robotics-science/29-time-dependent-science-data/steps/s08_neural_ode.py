"""A neural ODE: a network gives the rate of change of a damped oscillator's state (x, v),
and RK4 integrates it between 30 uneven observation times in 15 time units. Trained with
solver steps of at most 0.1, 1 and 3; scored on the truth at the observations and from 15
to 30, with its own step and with a fine one."""
import numpy as np
import odes
import torch

rng = np.random.default_rng(8)
times = torch.tensor(np.sort(np.r_[0, rng.uniform(0, 15, 29)]), dtype=torch.float32)
z0 = torch.tensor([1.0, 0.0])
obs = odes.observe(odes.oscillator, times, z0, 0.02, rng)
later = torch.cat([times, torch.linspace(15, 30, 61)[1:]])
with torch.no_grad():
    truth = odes.integrate(odes.oscillator, z0, later, 0.01)
n = len(times)
print(f"largest gap between observations {torch.diff(times).max():.2f}")
print("step   loss    error: at the observations  15 to 30  15 to 30 with step 0.01")
for h in (0.1, 1.0, 3.0):
    torch.manual_seed(0)
    field = odes.Field()
    loss = odes.fit(field, times, obs, h, steps=800)
    with torch.no_grad():
        own = odes.integrate(field, obs[0], later, h)
        fine = odes.integrate(field, obs[0], later, 0.01)
    rms = [float((p - truth)[k].pow(2).mean().sqrt()) for p, k in
           ((own, slice(0, n)), (own, slice(n, None)), (fine, slice(n, None)))]
    print(f"{h:4.1f}  {loss:.4f}  {rms[0]:26.3f}  {rms[1]:8.3f}  {rms[2]:24.3f}")
