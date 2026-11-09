"""SGD with momentum, in lockstep with PyTorch."""
import numpy as np
import torch
from lab.micro import SGD, Linear, ReLU, Sequential, Tensor, cross_entropy, manual_seed
from sklearn.datasets import load_digits
from torch.nn import functional as F


class Momentum(SGD):
    def __init__(self, parameters, lr, beta):
        super().__init__(parameters, lr)
        self.beta, self.velocity = beta, [None] * len(self.parameters)

    def step(self):
        for i, p in enumerate(self.parameters):
            v = p.grad.copy() if self.velocity[i] is None else self.beta * self.velocity[i] + p.grad
            self.velocity[i] = v
            p.data -= self.lr * v


digits = load_digits()
x, y = digits.data[:64] / 16.0, digits.target[:64]
manual_seed(0)
ours = Sequential(Linear(64, 32), ReLU(), Linear(32, 10))
theirs = torch.nn.Sequential(torch.nn.Linear(64, 32), torch.nn.ReLU(), torch.nn.Linear(32, 10)).double()
theirs.load_state_dict({k: torch.tensor(v) for k, v in ours.state_dict().items()})
opt = Momentum(ours.parameters(), 0.1, 0.9)
sgd = torch.optim.SGD(theirs.parameters(), lr=0.1, momentum=0.9)
for _ in range(20):
    opt.zero_grad()
    cross_entropy(ours(Tensor(x)), y).backward()
    opt.step()
    sgd.zero_grad()
    F.cross_entropy(theirs(torch.tensor(x)), torch.tensor(y)).backward()
    sgd.step()
gap = max(np.abs(p.data - q.detach().numpy()).max()
          for p, q in zip(ours.parameters(), theirs.parameters(), strict=True))
print(f"after 20 steps, largest parameter difference: {gap:.1e}")
