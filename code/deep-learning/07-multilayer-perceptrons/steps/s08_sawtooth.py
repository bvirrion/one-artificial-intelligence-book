import torch
from torch import nn


def triangle_layer():
    """One hidden layer of 3 units, then the mix 2, -4, 2: maps [0, 1] onto itself, up and down once."""
    inp = nn.Linear(1, 3)
    with torch.no_grad():
        inp.weight.copy_(torch.tensor([[1.0], [1.0], [1.0]]))
        inp.bias.copy_(torch.tensor([0.0, -0.5, -1.0]))
    out = nn.Linear(3, 1)
    with torch.no_grad():
        out.weight.copy_(torch.tensor([[2.0, -4.0, 2.0]]))
        out.bias.zero_()
    return [inp, nn.ReLU(), out]


def sawtooth(k):
    return nn.Sequential(*[m for _ in range(k) for m in triangle_layer()]).double()


def pieces(net):
    x = torch.linspace(0, 1, 2**16 + 1, dtype=torch.float64).unsqueeze(1)
    with torch.no_grad():
        y = net(x).flatten()
    slope = (y[1:] - y[:-1]) * 2**16
    return 1 + int((slope[1:] - slope[:-1]).abs().gt(1e-6).sum().item())


for k in range(1, 7):
    net = sawtooth(k)
    n = sum(p.numel() for p in net.parameters())
    print(f"{k} triangles  {n:3d} parameters  pieces on [0, 1]: {pieces(net)}")
