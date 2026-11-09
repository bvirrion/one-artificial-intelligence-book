import math

import torch
from s01_kernel import circle, init, net
from s02_jacobian import jacobian
from s05_change import train

x, grid = circle(30), circle(360)
y = torch.sin(2 * torch.linspace(0, 2 * math.pi, 31)[:-1])


def flat(p):
    return torch.cat([v.flatten() for v in p.values()])


def linearised(p, lr=1.0, steps=1_000):
    """The model f0(x) + J0(x) (theta - theta0), trained by the same gradient descent:
    its outputs on the grid after training."""
    j, j_grid = jacobian(p, x), jacobian(p, grid)
    f0, f0_grid, delta = net(p, x), net(p, grid), torch.zeros(j.shape[1])
    for _ in range(steps):
        delta = delta - lr * j.T @ (f0 + j @ delta - y) / len(x)
    return f0_grid + j_grid @ delta


if __name__ == "__main__":
    print("width   moved |theta - theta0| / |theta0|   largest gap on 360 points   "
          "largest output")
    for width in (64, 256, 1_024, 4_096):
        p = init(width)
        trained = train(p, x, y)
        real, lin = net(trained, grid), linearised(p)
        moved = (flat(trained) - flat(p)).norm() / flat(p).norm()
        print(f"{width:6,d}{moved:31.4f}{(real - lin).abs().max():28.4f}"
              f"{real.abs().max():17.3f}")
