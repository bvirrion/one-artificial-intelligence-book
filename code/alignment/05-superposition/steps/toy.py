"""Ch. 5's toy model of superposition (after Elhage et al. 2022): n sparse features squeezed
into m dimensions and read back, h = W x, x' = ReLU(W^T h + b). Many models train at once,
one per instance, each with its own sparsity and importances.

    features(instances, n, batch, sparsity, generator) -> (instances, batch, n)
    Toy(instances, n, m, relu=True, seed=0)           .W (instances, m, n), .b (instances, n)
    train(model, sparsity, importance, steps=5000, batch=1024, lr=1e-3, seed=0) -> losses
"""
import torch
from torch import nn


def features(instances, n, batch, sparsity, generator):
    """Each feature is 0 with probability `sparsity` (one value per instance), else uniform
    on [0, 1]."""
    s = torch.as_tensor(sparsity, dtype=torch.float).reshape(-1, 1, 1).expand(instances, 1, 1)
    on = torch.rand(instances, batch, n, generator=generator) >= s
    return torch.rand(instances, batch, n, generator=generator) * on


class Toy(nn.Module):
    def __init__(self, instances, n, m, relu=True, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        scale = (2 / (m + n)) ** 0.5
        self.W = nn.Parameter(torch.randn(instances, m, n, generator=g) * scale)
        self.b = nn.Parameter(torch.zeros(instances, n))
        self.relu = relu

    def forward(self, x):  # x (instances, batch, n)
        h = torch.einsum("imn,ibn->ibm", self.W, x)  # squeeze: n features into m numbers
        out = torch.einsum("imn,ibm->ibn", self.W, h) + self.b[:, None]  # read back with W^T
        return torch.relu(out) if self.relu else out


def train(model, sparsity, importance, steps=5000, batch=1024, lr=1e-3, seed=0):
    """Adam on the importance-weighted squared error; returns each instance's final loss."""
    instances, n = model.b.shape
    importance = torch.as_tensor(importance, dtype=torch.float).expand(instances, n)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        x = features(instances, n, batch, sparsity, g)
        loss = (importance[:, None] * (x - model(x)) ** 2).mean(1).sum(1)  # per instance
        opt.zero_grad()
        loss.sum().backward()
        opt.step()
    return loss.detach()
