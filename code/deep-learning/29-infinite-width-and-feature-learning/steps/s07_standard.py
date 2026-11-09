import math

import torch
from s01_kernel import circle, init, net
from s02_jacobian import ntk
from torch.func import jacrev


def standard(p):
    """The same network in the standard parameterisation: the scale moves into the weights,
    W ~ N(0, 1/d) and a ~ N(0, 1/n), and the formula is a . relu(W x)."""
    n, d = p["w"].shape
    return {"w": p["w"] / math.sqrt(d), "a": p["a"] / math.sqrt(n)}


def net_sp(q, x):
    return torch.relu(x @ q["w"].T) @ q["a"]


def ntk_sp(q, x):
    j = jacrev(net_sp)(q, x)
    j = torch.cat([j[k].reshape(len(x), -1) for k in q], 1)
    return j @ j.T


if __name__ == "__main__":
    x = circle(30)
    print("width   same outputs   mean of Theta(x, x): NTK    standard   standard / width")
    for width in (64, 256, 1_024, 4_096, 16_384):
        p = init(width)
        same = torch.allclose(net(p, x), net_sp(standard(p), x))
        diag, diag_sp = ntk(p, x).diag().mean(), ntk_sp(standard(p), x).diag().mean()
        print(f"{width:6,d}{str(same):>14}{diag:27.4f}{diag_sp:11.1f}"
              f"{diag_sp / width:19.4f}")
