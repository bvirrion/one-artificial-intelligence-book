import math

import torch
from lab.toy2d import Mixture
from s02_sde import euler_maruyama, ou_diffusion, ou_drift

MIX = Mixture(torch.tensor([0.7, 0.3]).double(),  # two modes on a line
              torch.tensor([[-1.0], [1.5]]).double(), torch.tensor([0.3, 0.2]).double())
X = torch.linspace(-6, 6, 601, dtype=torch.float64)  # the grid, dx = 0.02


def density(mix, x=X):
    return mix.log_density(x[:, None]).exp()


def ou_marginal(t):  # x(t) = e^-t x(0) + sqrt(1 - e^-2t) z for dx = -x dt + sqrt(2) dW
    return MIX.scaled(math.exp(-t), math.sqrt(1 - math.exp(-2 * t)))


def fokker_planck(p, t, dt, x=X):
    """dp/dt = -dJ/dx with the flux J = -x p - dp/dx, J = 0 at both ends: mass is kept."""
    dx, mid = float(x[1] - x[0]), (x[1:] + x[:-1]) / 2
    for _ in range(round(t / dt)):
        flux = -mid * (p[1:] + p[:-1]) / 2 - (p[1:] - p[:-1]) / dx
        zero = flux.new_zeros(1)
        p = p - dt / dx * torch.diff(flux, prepend=zero, append=zero)
    return p


def l1(p, q, x=X):  # integral of |p - q| over the grid
    return float((p - q).abs().sum() * (x[1] - x[0]))


def histogram(samples, x=X):  # a density on the grid's cells, centred on its points
    dx = float(x[1] - x[0])
    counts = torch.histc(samples, len(x), float(x[0]) - dx / 2, float(x[-1]) + dx / 2)
    return counts / len(samples) / dx


if __name__ == "__main__":
    gen, p = torch.Generator().manual_seed(0), density(MIX)
    x = MIX.sample(100000, gen)[:, 0].double()
    for t0, t1 in ((0.0, 0.1), (0.1, 0.5), (0.5, 2.0)):
        p = fokker_planck(p, t1 - t0, 1e-4)
        x, _ = euler_maruyama(ou_drift, ou_diffusion, x, t0, t1, round((t1 - t0) * 1000), gen)
        exact = density(ou_marginal(t1))
        fresh = ou_marginal(t1).sample(100000, gen)[:, 0].double()
        print(f"t = {t1:.1f}: L1 to exact: grid {l1(p, exact):.1e},"
              f" histogram {l1(histogram(x), exact):.3f}"
              f" (exact draws {l1(histogram(fresh), exact):.3f}), mass {l1(p, 0 * p):.6f}")
    too_big = fokker_planck(density(MIX), 0.1, 3e-4)
    print(f"dt = 3e-4: smallest value {float(too_big.min()):.1e},"
          f" mass {float(too_big.sum() * 0.02):.1e}")
