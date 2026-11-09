import numpy as np
import torch
from lab.micro import SGD, Linear, ReLU, Sequential, Tensor, cross_entropy, manual_seed

manual_seed(0)
model = Sequential(Linear(4, 8), ReLU(), Linear(8, 3))
print("keys:", list(model.state_dict()))

saved = model.state_dict()
x, y = Tensor(np.ones((2, 4))), [0, 2]
before = cross_entropy(model(x), y).data
opt = SGD(model.parameters(), lr=0.1)
opt.zero_grad()
cross_entropy(model(x), y).backward()
opt.step()
print(f"after a step: {cross_entropy(model(x), y).data:.6f}, was {before:.6f}")
model.load_state_dict(saved)
print(f"after a load: {cross_entropy(model(x), y).data:.6f}")

torch.manual_seed(0)
theirs = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 3)).double()
weights = {k: v.detach().numpy() for k, v in theirs.state_dict().items()}
print("PyTorch's keys match:", set(weights) == set(model.state_dict()))
model.load_state_dict(weights)
probe = np.random.default_rng(1).normal(size=(2, 4))
gap = np.abs(model(Tensor(probe)).data - theirs(torch.tensor(probe)).detach().numpy()).max()
print(f"largest output difference after loading: {gap:.1e}")
