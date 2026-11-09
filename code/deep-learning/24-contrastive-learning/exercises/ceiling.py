"""Weekend problem: the ln K ceiling of the InfoNCE estimate, on a planted pair of known mutual information.

x ~ N(0, I_d) and y = rho x + sqrt(1 - rho^2) e, with e ~ N(0, I_d) independent of x. Their mutual
information is -d/2 ln(1 - rho^2). The critic is the best there is, the log density ratio
f(x, y) = ln p(y | x) - ln p(y) up to a constant, so whatever gap the estimate shows is the estimator's,
not a network's.
"""
import math
import sys

import torch
from torch.nn import functional as F

D, RHO = (int(sys.argv[1]) if len(sys.argv) > 1 else 8), 0.95


def pairs(n, g):
    x = torch.randn(n, D, generator=g, dtype=torch.float64)
    return x, RHO * x + math.sqrt(1 - RHO**2) * torch.randn(n, D, generator=g, dtype=torch.float64)


def critic(x, y):
    """scores[i, j] = ln p(y_j | x_i) - ln p(y_j) + constant, the optimal critic."""
    squared = (y**2).sum(1)[None, :] - 2 * RHO * x @ y.T + RHO**2 * (x**2).sum(1)[:, None]
    return -squared / (2 * (1 - RHO**2)) + (y**2).sum(1)[None, :] / 2


def estimate(n, g, marginal=True):
    """ln K - InfoNCE with K = n candidates for each x: its own y and the n - 1 others.

    marginal=False leaves out the -ln p(y) term, a critic that knows only p(y | x).
    """
    x, y = pairs(n, g)
    scores = critic(x, y) - (0 if marginal else (y**2).sum(1)[None, :] / 2)
    return math.log(n) - F.cross_entropy(scores, torch.arange(n)).item()


if __name__ == "__main__":
    print(f"mutual information {-D / 2 * math.log(1 - RHO**2):.3f} nats")
    print("    K    ln K   estimate   ln K - estimate   estimate without -ln p(y)")
    for k in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
        g = torch.Generator().manual_seed(k)
        e = sum(estimate(k, g) for _ in range(20)) / 20
        g = torch.Generator().manual_seed(k)
        w = sum(estimate(k, g, marginal=False) for _ in range(20)) / 20
        print(f"{k:5d}  {math.log(k):6.3f}  {e:9.3f}  {math.log(k) - e:16.3f}  {w:26.3f}")
    if D == 1:
        g = torch.Generator().manual_seed(0)
        batches = [estimate(16, g) for _ in range(1_000)]
        above = sum(b > -D / 2 * math.log(1 - RHO**2) for b in batches) / 1_000
        print(f"K = 16, 1,000 batches: mean {sum(batches) / 1_000:.3f}, largest {max(batches):.3f},"
              f" above the information {above:.1%}")
    print(f"K for ln K to reach the mutual information: {math.exp(-D / 2 * math.log(1 - RHO**2)):,.0f}")
