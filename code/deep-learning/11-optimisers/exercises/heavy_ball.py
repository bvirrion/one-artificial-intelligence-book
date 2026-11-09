"""The weekend problem: heavy ball on a quadratic with eigenvalues 1 and kappa, at the best step and momentum."""
import math

import torch


def iteration_matrix(curvature, lr, beta):
    return torch.tensor([[1 + beta - lr * curvature, -beta], [1.0, 0.0]], dtype=torch.float64)


def spectral_radius(kappa, lr, beta):
    return max(torch.linalg.eigvals(iteration_matrix(c, lr, beta)).abs().max().item() for c in (1.0, kappa))


def steps_to_tolerance(kappa, lr, beta, tol=1e-6):
    curvature = torch.tensor([1.0, kappa], dtype=torch.float64)
    p, previous = torch.ones(2, dtype=torch.float64), torch.ones(2, dtype=torch.float64)
    for step in range(1, 1_000_000):
        p, previous = p - lr * curvature * p + beta * (p - previous), p
        if p.norm() < tol:
            return step
        if p.norm() > 1e6:
            return "diverges"
    return "too slow"


print("kappa  rate plain (k-1)/(k+1)  radius plain  rate momentum (sk-1)/(sk+1)  radius momentum  steps plain"
      "  steps mom.")
for kappa in (10, 100, 1000):
    root = math.sqrt(kappa)
    plain_lr, lr, beta = 2 / (1 + kappa), 4 / (1 + root) ** 2, ((root - 1) / (root + 1)) ** 2
    print(f"{kappa:5d}  {(kappa - 1) / (kappa + 1):22.5f}  {spectral_radius(kappa, plain_lr, 0.0):12.5f}"
          f"  {(root - 1) / (root + 1):27.5f}  {spectral_radius(kappa, lr, beta):15.5f}"
          f"  {steps_to_tolerance(kappa, plain_lr, 0.0):11d}  {steps_to_tolerance(kappa, lr, beta):10d}")
print("kappa = 100, best lr 4/121, other momentums:")
for beta in (0.0, 0.6, 0.8, 0.9):
    print(f"  momentum {beta}: {steps_to_tolerance(100, 4 / 121, beta)}")
