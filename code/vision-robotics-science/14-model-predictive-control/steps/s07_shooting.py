"""The swing-up from hanging still, planned over 100 steps (5 s). Direct shooting: the
100 torques are the variables, the cost is a rollout of the simulator written in torch,
and Adam follows its gradient, projecting the torques back into the motor's +-2 N m.
Against it, the cross-entropy method of Book 4 on the same plan, rolled out in NumPy."""
import numpy as np
import torch
from lab.rl_control import swing
from pendopt import rollout

torch.manual_seed(0)
N = 100


def cost(u):
    th = torch.tensor(np.pi, dtype=torch.float64)
    om, total = torch.zeros((), dtype=torch.float64), 0
    for t in range(N):
        wrapped = torch.remainder(th + np.pi, 2 * np.pi) - np.pi
        total = total + wrapped**2 + 0.1 * om**2 + 0.001 * u[t] ** 2
        om = torch.clamp(om + (15 * torch.sin(th) + 3 * u[t]) * 0.05, -8, 8)
        th = th + om * 0.05
    return total


u = torch.zeros(N, dtype=torch.float64, requires_grad=True)
adam = torch.optim.Adam([u], lr=0.05)
for it in range(401):
    value = cost(u)
    adam.zero_grad()
    value.backward()
    if it in (0, 10, 50, 100, 200, 400):
        g = u.grad.abs().numpy()
        print(f"shooting, iteration {it:3d}: cost {value.item():6.1f}; mean |gradient| "
              f"{g[:10].mean():5.2f} (first 10), {g[-10:].mean():.2f} (last 10)")
    adam.step()
    with torch.no_grad():
        u.clamp_(-2, 2)
rng, mean, std = np.random.default_rng(0), np.zeros(N), np.ones(N)
for _ in range(60):
    plans = np.clip(mean + std * rng.standard_normal((200, N)), -2, 2)
    x, costs = np.tile([np.pi, 0.0], (200, 1)), np.zeros(200)
    for t in range(N):
        x, reward = swing(x, plans[:, t])
        costs -= reward
    elites = plans[np.argsort(costs)[:20]]
    mean, std = elites.mean(0), elites.std(0) + 1e-3
print(f"CEM, 60 rounds of 200 plans: the mean plan costs "
      f"{rollout([np.pi, 0.0], mean)[1]:.1f}")
