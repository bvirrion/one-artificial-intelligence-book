import torch
from lab.toy2d import mixture

RING, T = mixture("ring8"), 1000
BETAS = torch.cat([torch.zeros(1), torch.linspace(1e-4, 0.02, T)]).double()  # beta_0 = 0


def forward_chain(x0, g, keep=(0, 10, 50, 100, 250, 500, 1000)):
    """x_k = sqrt(1 - beta_k) x_(k-1) + sqrt(beta_k) z, k = 1..T; returns {k: x_k}."""
    x, seen = x0.double(), {0: x0.double()}
    for k in range(1, T + 1):
        x = (1 - BETAS[k]).sqrt() * x + BETAS[k].sqrt() * torch.randn(x.shape, generator=g,
                                                                     dtype=torch.float64)
        if k in keep:
            seen[k] = x
    return seen


if __name__ == "__main__":
    g = torch.Generator().manual_seed(0)
    for k, x in forward_chain(RING.sample(20000, g), g).items():
        r = x.norm(dim=1)
        print(f"step {k:4d}: mean ({x[:, 0].mean():+.3f}, {x[:, 1].mean():+.3f}),"
              f" variance per axis {x.var(0).mean():.3f}, mean radius {r.mean():.3f}")
