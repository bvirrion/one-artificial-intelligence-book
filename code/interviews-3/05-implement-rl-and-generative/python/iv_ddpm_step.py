import math

import torch


def ddpm_step(eps_model, betas, x, k, generator):
    """x_{k-1} from x_k: the posterior mean written with the predicted noise, plus
    noise of variance beta_k; no noise at k = 1. betas[0] = 0, betas[1..T]."""
    alpha_bar = torch.cumprod(1 - betas, 0)
    beta, ab = float(betas[k]), float(alpha_bar[k])
    t = torch.full((len(x),), k / (len(betas) - 1), dtype=torch.float32)
    eps = eps_model(x, t)
    mean = (x - beta / math.sqrt(1 - ab) * eps) / math.sqrt(1 - beta)
    if k == 1:
        return mean
    return mean + math.sqrt(beta) * torch.randn(x.shape, generator=generator,
                                                dtype=x.dtype)
