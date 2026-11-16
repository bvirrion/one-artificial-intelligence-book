import math

import torch
from s01_points import points


def kde_log_density(x, centres, h, chunk=4096):
    """log of (1/n) sum_i N(x; centre_i, h^2 I), with logsumexp so that nothing underflows."""
    d = x.shape[1]
    out = []
    for part in x.double().split(chunk):  # 4096 rows at a time, to bound the memory
        d2 = torch.cdist(part, centres.double()) ** 2  # squared distances to every centre
        log_kernel = -d2 / (2 * h**2) - d / 2 * math.log(2 * math.pi * h**2)
        out.append(torch.logsumexp(log_kernel, dim=1) - math.log(len(centres)))
    return torch.cat(out)


if __name__ == "__main__":
    train, test = points()
    h = 0.05
    xs = torch.linspace(-4, 4, 201)  # cells of side 0.04, smaller than the bandwidth
    grid = torch.cartesian_prod(xs, xs)
    cell = (xs[1] - xs[0]).item() ** 2
    total = kde_log_density(grid, train, h).exp().sum().item() * cell
    print(f"bandwidth {h}: the density sums to {total:.4f} on a grid over [-4, 4]^2")
    print(f"train log-likelihood: {kde_log_density(train, train, h).mean().item():.3f}")
    print(f"test log-likelihood:  {kde_log_density(test, train, h).mean().item():.3f}")
