import time

import torch
from torch import nn
from torch.func import jacrev, vmap


def logdet_by_autograd(f, x):
    """log |det df/dx| at each row of x: build the full d x d Jacobian, then factorise it."""
    jac = vmap(jacrev(f))(x)
    return torch.linalg.slogdet(jac).logabsdet


def residual(net):
    """x -> x + net(x), a general invertible-looking map with a full Jacobian."""
    return lambda v: v + net(v)


if __name__ == "__main__":
    torch.manual_seed(0)
    print("   d  ms per point  ratio to the previous d")
    previous = None
    for d in (64, 128, 256, 512, 1024):
        f = residual(nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, d)))
        x = torch.randn(16, d)
        logdet_by_autograd(f, x)  # warm up
        start = time.perf_counter()
        for _ in range(3):
            logdet_by_autograd(f, x)
        ms = (time.perf_counter() - start) / (3 * 16) * 1000
        ratio = f"{ms / previous:6.1f}" if previous else "     -"
        print(f"{d:4d}  {ms:12.2f}  {ratio}")
        previous = ms
