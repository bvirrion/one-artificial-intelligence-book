"""Two-step sampling of the two consistency models, re-noising the first jump to t = 0.25,
0.5 or 0.75."""
import _path  # noqa: F401
import torch
from s01_one_step import quality
from s08_cd import cd, jump
from s09_ct import ct

noise = torch.randn(20000, 2, generator=torch.Generator().manual_seed(1))
z = torch.randn(noise.shape, generator=torch.Generator().manual_seed(8))
for name, model in (("distilled", cd()), ("trained  ", ct())):
    with torch.no_grad():
        first = jump(model, noise, torch.ones(20000))
        print(f"{name}, 1 step:        {quality(first)}")
        for t in (0.25, 0.5, 0.75):
            x = jump(model, (1 - t) * first + t * z, torch.full((20000,), t))
            print(f"{name}, 2 steps, t {t}: {quality(x)}")
