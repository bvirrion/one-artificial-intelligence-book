import torch
from lab.toy2d import modes_covered
from s01_forward import BETAS, RING, T
from s02_closed_form import ALPHA_BAR
from s06_train import trained


def sample(model, n, g, keep=()):
    """Ancestral sampling: from x_T ~ N(0, I), step k: the mean of q(x_(k-1) | x_k, x0) with
    the noise guess turned into x0, plus noise of variance beta_k (none at k = 1)."""
    x, seen = torch.randn(n, 2, generator=g, dtype=torch.float64), {}
    for k in range(T, 0, -1):
        with torch.no_grad():
            eps = model(x, torch.full((n,), k / T)).double()
        ab, beta = ALPHA_BAR[k], BETAS[k]
        x = (x - beta / (1 - ab).sqrt() * eps) / (1 - beta).sqrt()
        if k > 1:
            x = x + beta.sqrt() * torch.randn(n, 2, generator=g, dtype=torch.float64)
        if k - 1 in keep:
            seen[k - 1] = x
    return x, seen


def report(x):
    r = modes_covered(x, RING)
    return (f"{r['modes']} of 8 modes, on a cluster {r['quality']:.3f},"
            f" counts {' '.join(map(str, r['counts']))}")


if __name__ == "__main__":
    g = torch.Generator().manual_seed(1)
    x, _ = sample(trained(), 4000, g)
    print("diffusion samples:", report(x))
    print("true samples:     ", report(RING.sample(4000, g)))
