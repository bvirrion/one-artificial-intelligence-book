import math

import torch
from torch import nn


def energy_net(seed=0, width=64):
    """Any network with one output: E(x). A quadratic term keeps exp(-E) integrable."""
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(2, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                        nn.Linear(width, 1))
    return lambda x: net(x)[:, 0] + (x ** 2).sum(1) / 8, net


def grid(lim=3.0, n=201):
    """n x n points on [-lim, lim]^2, and the area of one cell."""
    xs = torch.linspace(-lim, lim, n)
    X, Y = torch.meshgrid(xs, xs, indexing="xy")
    return torch.stack([X.flatten(), Y.flatten()], 1), (xs[1] - xs[0]).item() ** 2


def log_partition(energy, lim=3.0, n=201):
    """log Z: the log of the sum of exp(-E) times the cell area over the grid."""
    pts, area = grid(lim, n)
    return torch.logsumexp(-energy(pts), 0) + math.log(area)


if __name__ == "__main__":
    energy, _ = energy_net()
    with torch.no_grad():
        e = energy(grid()[0])
        log_z, wide = log_partition(energy), log_partition(energy, 8.0, 801)
        print(f"energy on [-3, 3]^2 from {e.min():.2f} to {e.max():.2f}")
        print(f"log Z on [-3, 3]^2 {log_z:.4f}, on [-8, 8]^2 {wide:.4f}:"
              f" {1 - math.exp(log_z - wide):.1%} of the mass lies outside the small grid")
        for point in ((0.0, 0.0), (2.0, 0.0), (-2.0, 2.0)):
            x = torch.tensor([point])
            print(f"p{point} = {torch.exp(-energy(x) - wide).item():.4f}")
