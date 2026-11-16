"""The flow, sampled from a grid that starts at t < 1 with pure noise there: a terminal SNR of
((1 - t) / t)^2 that the model never saw."""
import _path  # noqa: F401
import torch
from lab.flowmatch import ode_sample
from s01_acceptance import reference
from s09_flow import flow

model, saved = flow()
ref, noise = reference(), torch.randn(250, 1, 28, 28, generator=torch.Generator().manual_seed(1))
with torch.no_grad():
    for start in (1.0, 0.99, 0.95, 0.9):
        grid = torch.linspace(start, 0, 51)
        x = ode_sample(model, noise.shape, None, x_init=noise, time_grid=grid)
        print(f"start t = {start:4}: SNR there {((1 - start) / start) ** 2:.2e}, mean pixel"
              f" {((x + 1) / 2).clamp(0, 1).mean():.4f} against {ref.mean():.4f}")
