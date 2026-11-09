"""Exercise 1: GAE at lambda 0 is the TD error, and at lambda 1 the return minus V, on s04's rollout."""
import torch
from lab.rl_ppo import gae

r = torch.tensor([[1.0], [0.0], [2.0], [1.0], [1.0], [0.0]])
v = torch.tensor([[0.5], [1.0], [1.5], [0.2], [0.4], [0.6]])
nv = torch.tensor([[1.0], [1.5], [9.0], [0.4], [0.6], [0.8]])
term = torch.tensor([[0], [0], [1], [0], [0], [0]])
end = torch.tensor([[0], [0], [1], [0], [0], [1]])
delta = r + 0.9 * (1 - term) * nv - v
print("TD errors        ", " ".join(f"{x:7.4f}" for x in delta[:, 0].tolist()))
print("GAE at lambda 0  ", " ".join(f"{x:7.4f}" for x in gae(r, v, nv, term, end, 0.9, 0.0)[0][:, 0].tolist()))
g = torch.zeros(6)
for t in range(5, -1, -1):
    ahead = nv[t, 0] if end[t, 0] else g[t + 1]
    g[t] = r[t, 0] + 0.9 * (1 - term[t, 0]) * ahead
print("return minus V   ", " ".join(f"{x:7.4f}" for x in (g - v[:, 0]).tolist()))
print("GAE at lambda 1  ", " ".join(f"{x:7.4f}" for x in gae(r, v, nv, term, end, 0.9, 1.0)[0][:, 0].tolist()))
