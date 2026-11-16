import torch
from lab.diffusion import ddim_grid, ddpm_step
from s01_baseline import S, quality, trained


def skipping(model, n, steps, g):
    """Ancestral steps at the visited k only, each with the one-step mean and beta_k, as if
    the next step were k - 1: what dropping steps from chapter 12's loop does."""
    x = torch.randn(n, 2, generator=g)
    with torch.no_grad():
        for k in ddim_grid(S.T, steps):
            x = ddpm_step(model, S, x, k, g)
    return x


if __name__ == "__main__":
    model = trained()
    for steps in (100, 10):
        x = skipping(model, 4000, steps, torch.Generator().manual_seed(1))
        print(f"skipping, {steps:3d} calls: {quality(x)}; spread {float(x.std()):.2f}")
