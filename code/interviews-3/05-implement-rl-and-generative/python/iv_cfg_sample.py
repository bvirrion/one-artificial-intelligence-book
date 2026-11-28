import torch
from iv_cfg import guided_eps
from iv_ddpm_step import ddpm_step


@torch.no_grad()
def cfg_sample(model, betas, cond, null, w, generator):
    """Ancestral sampling of one 2-d point per label in cond, with guidance w."""
    x = torch.randn((len(cond), 2), generator=generator, dtype=torch.float64)

    def eps_model(x, t):
        return guided_eps(model, x, t, cond, null, w)

    for k in range(len(betas) - 1, 0, -1):
        x = ddpm_step(eps_model, betas, x, k, generator)
    return x
