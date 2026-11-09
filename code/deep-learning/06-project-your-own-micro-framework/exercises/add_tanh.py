"""A new operation, with its test against PyTorch."""
import numpy as np
import torch
from lab.micro import Module, Tensor


def tanh(x):
    a = np.tanh(x.data)
    return Tensor(a, (x,), lambda g: (g * (1 - a * a),), "tanh")


class Tanh(Module):
    def forward(self, x):
        return tanh(x)


worst = 0.0
for seed in range(10):
    x0 = np.random.default_rng(seed).normal(size=(5, 3))
    x, t = Tensor(x0), torch.tensor(x0, requires_grad=True)
    Tanh()(x).mean().backward()
    torch.tanh(t).mean().backward()
    worst = max(worst, np.abs(x.grad - t.grad.numpy()).max())
print(f"largest difference over 10 points: {worst:.1e}")
