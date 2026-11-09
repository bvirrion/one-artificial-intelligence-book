import numpy as np
import torch
from lab import micro


class Adam:
    """Adam as the PyTorch documentation writes it, for micro's parameters."""

    def __init__(self, parameters, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.parameters, self.lr, self.betas, self.eps = list(parameters), lr, betas, eps
        self.m = [np.zeros_like(p.data) for p in self.parameters]
        self.v = [np.zeros_like(p.data) for p in self.parameters]
        self.t = 0

    def zero_grad(self):
        for p in self.parameters:
            p.grad = np.zeros_like(p.data)

    def step(self):
        self.t += 1
        b1, b2 = self.betas
        for p, m, v in zip(self.parameters, self.m, self.v, strict=True):
            m[:] = b1 * m + (1 - b1) * p.grad
            v[:] = b2 * v + (1 - b2) * p.grad**2
            p.data -= self.lr * self.direction(m, v)

    def direction(self, m, v):
        """The bias-corrected moments, and eps outside the root."""
        b1, b2 = self.betas
        m_hat, v_hat = m / (1 - b1**self.t), v / (1 - b2**self.t)
        return m_hat / (np.sqrt(v_hat) + self.eps)


def kaiming_(layer, rng):
    """He initialisation for a layer that feeds a ReLU: weights N(0, 2/fan_in), bias 0."""
    fan_in = layer.weight.shape[1]
    layer.weight.data = rng.normal(0.0, np.sqrt(2.0 / fan_in), layer.weight.shape)
    layer.bias.data = np.zeros(layer.bias.shape)


rng = np.random.default_rng(0)
start, target = rng.normal(size=(5, 3)), rng.normal(size=(5, 3))
ours = micro.Parameter(start.copy())
theirs = torch.tensor(start, requires_grad=True)
opt_ours, opt_theirs = Adam([ours], lr=0.1), torch.optim.Adam([theirs], lr=0.1)
for _ in range(100):
    loss = ((ours - micro.Tensor(target)) * (ours - micro.Tensor(target))).sum()
    opt_ours.zero_grad()
    loss.backward()
    opt_ours.step()
    opt_theirs.zero_grad()
    ((theirs - torch.tensor(target)) ** 2).sum().backward()
    opt_theirs.step()
gap = np.abs(ours.data - theirs.detach().numpy()).max()
print(f"after 100 Adam steps: largest difference from torch.optim.Adam {gap:.1e}")
layer = micro.Linear(784, 256)
kaiming_(layer, np.random.default_rng(1))
std = layer.weight.data.std()
print(f"Kaiming: weight std {std:.4f} against sqrt(2/784) = {np.sqrt(2 / 784):.4f}")
