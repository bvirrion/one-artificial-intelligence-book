import math

import torch


def linear_log_density(y, a):
    """y = A x with x ~ N(0, I): log p(y) = log N(A^-1 y) - log |det A|."""
    x = torch.linalg.solve(a, y.T).T
    log_base = -0.5 * (x**2).sum(1) - math.log(2 * math.pi)
    return log_base - torch.linalg.slogdet(a).logabsdet


if __name__ == "__main__":
    a = torch.tensor([[2.0, 1.0], [0.0, 1.5]], dtype=torch.float64)
    det = torch.linalg.det(a).item()
    print(f"det A = {det:.2f}: areas grow by {det:.2f}, so densities shrink by {det:.2f}")
    g = torch.Generator().manual_seed(0)
    y = torch.randn(2_000_000, 2, generator=g, dtype=torch.float64) @ a.T
    half = 0.05
    for centre in ((0.0, 0.0), (1.0, 0.5), (-2.0, -1.0)):
        c = torch.tensor(centre, dtype=torch.float64)
        sampled = ((y - c).abs() < half).all(1).double().mean() / (2 * half) ** 2
        formula = linear_log_density(c[None], a).exp().item()
        print(f"box at {centre}: sampled {sampled:.4f}, formula {formula:.4f},"
              f" formula without the determinant {formula * det:.4f}")
