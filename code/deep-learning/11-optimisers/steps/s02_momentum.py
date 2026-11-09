import math

import torch


def steps_to_tolerance(kappa, momentum, tol=1e-6, limit=200_000):
    curvature = torch.tensor([1.0, kappa], dtype=torch.float64)
    if momentum:
        lr = 4 / (1 + math.sqrt(kappa)) ** 2
        beta = ((math.sqrt(kappa) - 1) / (math.sqrt(kappa) + 1)) ** 2
    else:
        lr, beta = 2 / (1 + kappa), 0.0
    p = torch.tensor([1.0, 1.0], dtype=torch.float64)
    velocity = torch.zeros(2, dtype=torch.float64)
    for step in range(1, limit):
        velocity = beta * velocity - lr * curvature * p
        p = p + velocity
        if p.norm() < tol:
            return step
    return limit


print("  kappa   steps, best plain step   steps, best momentum   sqrt(kappa)")
for kappa in (10, 100, 1000, 10000):
    plain, heavy = steps_to_tolerance(kappa, False), steps_to_tolerance(kappa, True)
    print(f"{kappa:7d}   {plain:22d}   {heavy:20d}   {math.sqrt(kappa):17.1f}   ratio {plain / heavy:.1f}")
