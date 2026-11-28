import math

import torch


def ddim_step(eps_model, alpha_bar, x, k, k_prev):
    """Deterministic DDIM (eta = 0) from step k to k_prev < k: predict x0, then move
    to the noise level of k_prev along the same predicted noise."""
    ab, ab_prev = float(alpha_bar[k]), float(alpha_bar[k_prev])
    T = len(alpha_bar) - 1
    eps = eps_model(x, torch.full((len(x),), k / T, dtype=torch.float32))
    x0 = (x - math.sqrt(1 - ab) * eps) / math.sqrt(ab)
    return math.sqrt(ab_prev) * x0 + math.sqrt(1 - ab_prev) * eps


def ddim_sample(eps_model, alpha_bar, x_T, steps):
    """From x_T at k = T down to k = 0 over `steps` rounded, evenly spaced steps."""
    T = len(alpha_bar) - 1
    grid = torch.linspace(T, 1, steps).round().long().tolist() + [0]
    x = x_T
    for k, k_prev in zip(grid[:-1], grid[1:], strict=True):
        x = ddim_step(eps_model, alpha_bar, x, k, k_prev)
    return x
