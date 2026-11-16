import torch
from s01_forward import BETAS
from s02_closed_form import ALPHA_BAR


def posterior(k):
    """q(x_(k-1) | x_k, x_0) = N(c0 x_0 + ck x_k, var): returns (c0, ck, var)."""
    ab, ab_prev, beta = ALPHA_BAR[k], ALPHA_BAR[k - 1], BETAS[k]
    c0 = ab_prev.sqrt() * beta / (1 - ab)
    ck = (1 - beta).sqrt() * (1 - ab_prev) / (1 - ab)
    return c0, ck, beta * (1 - ab_prev) / (1 - ab)


if __name__ == "__main__":
    g, x0, n = torch.Generator().manual_seed(0), 2.0, 200000
    for k in (10, 100, 500):
        z1, z2 = (torch.randn(n, generator=g, dtype=torch.float64) for _ in range(2))
        prev = ALPHA_BAR[k - 1].sqrt() * x0 + (1 - ALPHA_BAR[k - 1]).sqrt() * z1
        xk = (1 - BETAS[k]).sqrt() * prev + BETAS[k].sqrt() * z2
        slope = torch.cov(torch.stack([xk, prev]))[0, 1] / xk.var()
        intercept = prev.mean() - slope * xk.mean()
        resid = (prev - intercept - slope * xk).var()
        c0, ck, var = posterior(k)
        print(f"step {k:3d}: formula c0 x0 {c0 * x0:.5f}, ck {ck:.5f}, variance {var:.3e}")
        print(f"{'simulated':>23s} {intercept:.5f},    {slope:.5f},          {resid:.3e}")
