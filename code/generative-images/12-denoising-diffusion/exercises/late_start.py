"""Exercise 5: start the reverse chain at step 500 or 300 from N(0, I), not at step 1000."""
import _path  # noqa: F401
import torch
from lab.diffusion import ddpm_step, linear_schedule
from s06_train import trained
from s07_sample import report

S, model = linear_schedule(1000), trained()
for start in (1000, 500, 300):
    g = torch.Generator().manual_seed(1)
    x = torch.randn(4000, 2, generator=g)
    with torch.no_grad():
        for k in range(start, 0, -1):
            x = ddpm_step(model, S, x, k, g)
    print(f"start at {start:4d}: {report(x)}")
    print(f"  mean radius {x.norm(dim=1).mean():.3f}")
