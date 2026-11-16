"""Exercise 4: ancestral sampling with the posterior variance instead of beta_k, through
lab.diffusion.ddpm_sample, same model and seed."""
import _path  # noqa: F401
import torch
from lab.diffusion import ddpm_sample, linear_schedule
from s06_train import trained
from s07_sample import report

S, model = linear_schedule(1000), trained()
for variance in ("beta", "posterior"):
    x = ddpm_sample(model, S, (4000, 2), torch.Generator().manual_seed(1), variance=variance)
    print(f"{variance:9s}: {report(x)}")
