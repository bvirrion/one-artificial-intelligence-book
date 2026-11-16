import math

import torch
from lab.diffusion import ddpm_sample
from s01_baseline import S, quality, trained
from s03_ddim import ddim, ddim_step


def sigma(k):  # the noise level of x / sqrt(alpha_bar_k): sqrt((1 - alpha_bar) / alpha_bar)
    return math.sqrt((1 - float(S.alpha_bar[k])) / float(S.alpha_bar[k]))


if __name__ == "__main__":
    model, ks, g = trained(), list(range(S.T, 0, -1)), torch.Generator().manual_seed(1)
    a = ddim(model, torch.randn(4000, 2, generator=g), ks, g, eta=1.0)
    g1 = torch.Generator().manual_seed(1)
    b = ddpm_sample(model, S, (4000, 2), g1, variance="posterior")
    print("DDIM, eta 1, 1000 calls:  ", quality(a))
    print("ancestral, posterior var.:", quality(b))
    print(f"largest gap between the two, same noise: {float((a - b).abs().max()):.1e}")
    x, k, k_next = torch.randn(5, 2, generator=g), 600, 550
    with torch.no_grad():
        eps = model(x, torch.full((5,), k / S.T))
        euler = x / math.sqrt(float(S.alpha_bar[k])) + (sigma(k_next) - sigma(k)) * eps
        step = ddim_step(model, x, k, k_next, g)
        gap = step - euler * math.sqrt(float(S.alpha_bar[k_next]))
    gap = float(gap.abs().max())
    print(f"DDIM step 600 -> 550 against Euler on dx/dsigma = eps: {gap:.1e}")
