import math

import torch
from s04_cfm import B0, B1, RING, trained
from s07_sample import quality, sample


def pf_ode(x, t):
    """Chapter 13's probability flow ODE of the VP SDE, with the ring's exact score."""
    beta, ab = B0 + (B1 - B0) * t, math.exp(-(B0 * t + (B1 - B0) * t * t / 2))
    score = RING.scaled(math.sqrt(ab), math.sqrt(1 - ab)).score(x.double())
    return (-0.5 * beta * (x.double() + score)).float()


if __name__ == "__main__":
    model, _ = trained(path="vp")
    g = torch.Generator().manual_seed(3)
    for t0 in (0.1, 0.3, 0.5, 0.9):
        ab = math.exp(-(B0 * t0 + (B1 - B0) * t0 * t0 / 2))
        noise = torch.randn(20000, 2, generator=g)
        x = math.sqrt(ab) * RING.sample(20000, g) + math.sqrt(1 - ab) * noise
        with torch.no_grad():
            learned = model(x, torch.full((20000,), t0))
        exact = pf_ode(x, t0)
        err, size = float(((learned - exact) ** 2).mean()), float((exact ** 2).mean())
        print(f"t = {t0:.1f}: error against the probability flow ODE {err:.4f}"
              f" per coordinate, field's own size {size:.3f}")
    noise = torch.randn(4000, 2, generator=torch.Generator().manual_seed(1))
    linear, _ = trained()
    for calls in (100, 20):
        print(f"{calls:3d} Euler calls: VP path {quality(sample(model, noise, calls))}")
        print(f"                linear path {quality(sample(linear, noise, calls))}")
