import torch

torch.set_default_dtype(torch.float64)


def early_stopped(curvatures, eta, steps):
    """Gradient descent from 0 on sum_j curv_j (w_j - 1)^2 / 2: the fraction of each w_j reached."""
    return 1 - (1 - eta * curvatures) ** steps


def penalised(curvatures, nu):
    """The minimum of the same loss plus nu |w|^2 / 2: each w_j is curv_j / (curv_j + nu)."""
    return curvatures / (curvatures + nu)


for kappa in (10.0, 1000.0):
    curvatures = torch.logspace(0, torch.log10(torch.tensor(kappa)).item(), 50)
    eta = 0.5 / kappa
    for steps in (10, 100, 1000, 10000):
        nu = 1 / (eta * steps)
        gap = (early_stopped(curvatures, eta, steps) - penalised(curvatures, nu)).abs()
        print(f"kappa {kappa:5.0f}  {steps:5d} steps  nu = 1/(eta t) = {nu:8.3f}   largest gap {gap.max():.3f}"
              f"   directions off by more than 0.05: {(gap > 0.05).sum():2d} of 50")
