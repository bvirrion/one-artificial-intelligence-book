import math

import torch
from s01_kernel import circle, init
from s02_jacobian import ntk


def limit(x, z=None):
    """The two-layer ReLU kernel at infinite width, for inputs with |x|^2 = d: Sigma + lam *
    Sigma-dot, with lam = x.z / d (Jacot et al.'s recursion; Arora et al.'s closed forms)."""
    z = x if z is None else z
    lam = (x @ z.T / x.shape[1]).clamp(-1.0, 1.0)
    angle = torch.arccos(lam)
    sigma = (lam * (math.pi - angle) + (1 - lam**2).sqrt()) / (2 * math.pi)
    return sigma + lam * (math.pi - angle) / (2 * math.pi)


if __name__ == "__main__":
    x = circle(30)
    exact = limit(x)
    print("width   spread between 5 starts   distance to the limit")
    for width in (16, 64, 256, 1_024, 4_096, 16_384):
        kernels = torch.stack([ntk(init(width, seed=s), x) for s in range(5)])
        spread = kernels.std(0).norm() / exact.norm()
        distance = torch.stack([(k - exact).norm() / exact.norm() for k in kernels]).mean()
        print(f"{width:6,d}{spread:26.4f}{distance:24.4f}")
