import torch
from iv_ddpm_step import ddpm_step


@torch.no_grad()
def ddpm_sample(eps_model, betas, shape, generator):
    """Ancestral sampling: x_T ~ N(0, I), then one ddpm_step for k = T..1."""
    x = torch.randn(shape, generator=generator, dtype=torch.float64)
    for k in range(len(betas) - 1, 0, -1):
        x = ddpm_step(eps_model, betas, x, k, generator)
    return x
