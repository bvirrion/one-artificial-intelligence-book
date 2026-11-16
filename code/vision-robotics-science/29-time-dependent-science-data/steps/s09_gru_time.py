"""A recurrent network that is told the time: a GRU cell reads each observed state and the
gap to the next one, and predicts the change. Trained on the same 30 observations, then run
on from the last observation to time 30, against the neural ODE with step 0.1."""
import numpy as np
import odes
import torch

rng = np.random.default_rng(8)
times = torch.tensor(np.sort(np.r_[0, rng.uniform(0, 15, 29)]), dtype=torch.float32)
z0 = torch.tensor([1.0, 0.0])
obs = odes.observe(odes.oscillator, times, z0, 0.02, rng)
far = torch.linspace(15, 30, 61)
with torch.no_grad():
    truth = odes.integrate(odes.oscillator, z0, torch.cat([times[:1], far]), 0.01)[1:]
torch.manual_seed(0)
cell, head = torch.nn.GRUCell(3, 32), torch.nn.Linear(32, 2)
opt = torch.optim.Adam([*cell.parameters(), *head.parameters()], 1e-2)


def step(z, dt, h):                    # one gap: the new memory and the predicted next state
    h = cell(torch.cat([z, dt.view(1)]).view(1, 3), h)
    return z + head(h)[0] * dt, h


for _ in range(800):
    h, loss = torch.zeros(1, 32), 0.0
    for k, dt in enumerate(torch.diff(times)):
        pred, h = step(obs[k], dt, h)
        loss = loss + ((pred - obs[k + 1]) ** 2).mean() / (len(times) - 1)
    opt.zero_grad()
    loss.backward()
    opt.step()
with torch.no_grad():
    h = torch.zeros(1, 32)
    for k, dt in enumerate(torch.diff(times)):
        _, h = step(obs[k], dt, h)
    z, out = obs[-1], []
    for dt in torch.diff(torch.cat([times[-1:], far])):
        z, h = step(z, dt, h)
        out.append(z)
torch.manual_seed(0)
field = odes.Field()
odes.fit(field, times, obs, 0.1, steps=800)
with torch.no_grad():
    ode = odes.integrate(field, obs[0], torch.cat([times, far]), 0.1)[len(times):]
print(f"GRU with gaps: loss {float(loss.detach()):.5f}; error from 15 to 30 "
      f"{float((torch.stack(out) - truth).pow(2).mean().sqrt()):.3f}")
print(f"neural ODE   : error from 15 to 30 {float((ode - truth).pow(2).mean().sqrt()):.3f}")
