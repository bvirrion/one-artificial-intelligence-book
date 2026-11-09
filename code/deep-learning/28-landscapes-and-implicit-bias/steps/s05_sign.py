import torch
from s04_power import power


def top(hvp, n, iters=100):
    """The largest eigenvalue. Power iteration finds the largest in magnitude, first; if
    it is negative, iterate on H - first * I, whose largest in magnitude is top - first."""
    first = power(hvp, n, iters)[0]
    if first >= 0:
        return first
    return power(lambda v: hvp(v) - first * v, n, iters)[0] + first


if __name__ == "__main__":
    saddle = torch.diag(torch.tensor([-6.0, 4.0, 1.0]))
    print(f"eigenvalues -6, 4, 1: power iteration {power(saddle.mv, 3)[0]:.4f}, "
          f"top {top(saddle.mv, 3):.4f}")
    bowl = torch.diag(torch.tensor([6.0, -4.0, 1.0]))
    print(f"eigenvalues 6, -4, 1: power iteration {power(bowl.mv, 3)[0]:.4f}, "
          f"top {top(bowl.mv, 3):.4f}")
