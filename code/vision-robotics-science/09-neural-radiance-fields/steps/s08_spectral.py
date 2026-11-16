"""Spectral bias on a line: an MLP fits sin(2 pi x) + 0.5 sin(16 pi x) on [0, 1]. How much of
each frequency is still missing after 100, 1,000 and 5,000 steps, from raw x and from
Fourier features of x with L = 3, whose highest has 4 periods on [0, 1], not 8."""
import torch
from nerf import encode

torch.manual_seed(0)
x = torch.linspace(0, 1, 256)[:, None]
y = torch.sin(2 * torch.pi * x) + 0.5 * torch.sin(16 * torch.pi * x)


def missing(residual, k):
    """Amplitude of sin(2 pi k x) left in the residual, as a share of the target's."""
    a = 2 * (residual * torch.sin(2 * torch.pi * k * x)).mean().item()
    return abs(a) / (1.0 if k == 1 else 0.5)


for L in (0, 3):
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(1 + 2 * L, 64), torch.nn.ReLU(),
                              torch.nn.Linear(64, 64), torch.nn.ReLU(),
                              torch.nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    inputs = encode(x * 2 - 1, L)
    for step in range(1, 5001):
        loss = ((net(inputs) - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in (100, 1000, 5000):
            with torch.no_grad():
                r = y - net(inputs)
            print(f"{'raw x' if L == 0 else 'L = 3'}, step {step:4d}: missing, frequency 1"
                  f" {missing(r, 1):.0%}, frequency 8 {missing(r, 8):.0%}")
