import math

import torch


def normal_log_density(x):
    return -0.5 * x**2 - 0.5 * math.log(2 * math.pi)


def pushed_density(y, inverse, derivative):
    """Change of variables: p_Y(y) = p_X(x) / |f'(x)| at x = f^-1(y)."""
    x = inverse(y)
    return (normal_log_density(x) - derivative(x).abs().log()).exp()


def cubic_inverse(y, steps=60):
    """Solve x^3 + x = y by bisection; the map is increasing, so the root is unique."""
    lo, hi = torch.full_like(y, -10.0), torch.full_like(y, 10.0)
    for _ in range(steps):
        mid = (lo + hi) / 2
        low = mid**3 + mid < y
        lo, hi = torch.where(low, mid, lo), torch.where(low, hi, mid)
    return (lo + hi) / 2


MAPS = {"tanh": (torch.tanh, torch.atanh, lambda x: 1 - torch.tanh(x) ** 2, 0.999),
        "x^3 + x": (lambda x: x**3 + x, cubic_inverse, lambda x: 3 * x**2 + 1, 6.0)}

if __name__ == "__main__":
    x = torch.randn(10**6, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    for name, (f, inverse, derivative, edge) in MAPS.items():
        edges = torch.linspace(-edge, edge, 41, dtype=torch.float64)
        counts = torch.histogram(f(x), bins=edges).hist
        width = edges[1] - edges[0]
        empirical = counts / (len(x) * width)
        fine = edges[0] + (torch.arange(40 * 100, dtype=torch.float64) + 0.5) * width / 100
        formula = pushed_density(fine, inverse, derivative).view(40, 100).mean(1)  # per bin
        print(f"{name:8s} largest gap, histogram against formula: "
              f"{(empirical - formula).abs().max():.4f} (peak density {formula.max():.3f})")
