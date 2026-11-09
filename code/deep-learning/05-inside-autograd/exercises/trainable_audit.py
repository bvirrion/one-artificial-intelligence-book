"""A test that every parameter gets a gradient. What does it find, and what does it wrongly accuse?"""
import torch
from torch import nn


def audit(net, x, y):
    net.zero_grad()
    nn.functional.cross_entropy(net(x), y).backward()
    return [n for n, p in net.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]


class Detached(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Linear(4, 4), nn.Linear(4, 3)

    def forward(self, x):
        return self.b(torch.relu(self.a(x)).detach())


class Dead(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Linear(4, 4), nn.Linear(4, 3)
        nn.init.constant_(self.a.bias, -100.0)

    def forward(self, x):
        return self.b(torch.relu(self.a(x)))


torch.manual_seed(0)
x, y = torch.randn(32, 4), torch.randint(0, 3, (32,))
good = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 3))
print("healthy:", audit(good, x, y))
print("detach in the middle:", audit(Detached(), x, y))
print("all units dead:", audit(Dead(), x, y))
