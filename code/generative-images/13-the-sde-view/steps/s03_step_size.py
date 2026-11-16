import math

import torch
from s02_sde import euler_maruyama, ou_diffusion, ou_drift

EXACT = 1 + 3 * math.exp(-2)  # E[x(1)^2] for the OU process from x(0) = 2


def em_bias(n):
    """E[x_n^2] of the Euler-Maruyama chain itself: m <- (1 - dt)^2 m + 2 dt, no sampling."""
    m, dt = 4.0, 1 / n
    for _ in range(n):
        m = (1 - dt) ** 2 * m + 2 * dt
    return m - EXACT


def em_slip(n, gen, paths=100000):
    """The same scheme with the noise scaled by dt instead of sqrt(dt)."""
    x, dt = torch.full((paths,), 2.0, dtype=torch.float64), 1 / n
    for _ in range(n):
        z = torch.randn(paths, generator=gen, dtype=x.dtype)
        x = x - x * dt + math.sqrt(2) * dt * z
    return x


if __name__ == "__main__":
    gen, biases = torch.Generator().manual_seed(0), []
    for n in (2, 4, 8, 16, 32, 64, 128, 256):
        x0 = torch.full((1000000,), 2.0, dtype=torch.float64)
        x, _ = euler_maruyama(ou_drift, ou_diffusion, x0, 0.0, 1.0, n, gen)
        err, se = abs(float((x ** 2).mean()) - EXACT), float((x ** 2).std()) / 1000
        biases.append(abs(em_bias(n)))
        order = f"{math.log2(biases[-2] / biases[-1]):.2f}" if len(biases) > 1 else "  - "
        print(f"dt 1/{n:<3d}: simulated weak error {err:.4f} (+- {se:.4f}),"
              f" the chain's own {biases[-1]:.5f}; order {order}")
    for n in (10, 100, 1000):
        var = float(em_slip(n, gen).var())
        print(f"noise times dt, n {n:4d}: variance at t = 1 {var:.5f}"
              f" (exact {1 - math.exp(-2):.4f})")
