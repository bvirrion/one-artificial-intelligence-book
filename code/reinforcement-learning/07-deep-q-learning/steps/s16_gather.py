import numpy as np
import torch
from lab.rl_replay import ReplayBuffer
from torch import nn

net = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 2))
buffer = ReplayBuffer(100, (4,), (), seed=0)
for i in range(100):
    buffer.add(np.zeros(4), i % 2, 1.0, np.zeros(4), False)
xs, acts, rs, xs2, ends = (torch.as_tensor(v) for v in buffer.sample(8))
print("shapes:", tuple(xs.shape), tuple(acts.shape))
try:
    net(xs).gather(1, acts)
except RuntimeError as error:
    print("RuntimeError:", error)
print("fixed:", tuple(net(xs).gather(1, acts[:, None]).shape))
print("and a slip that runs: (B, 1) minus (B,) has shape", tuple((net(xs).gather(1, acts[:, None]) - rs).shape))
