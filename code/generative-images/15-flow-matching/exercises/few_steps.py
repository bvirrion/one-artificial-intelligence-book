"""Exercise 5: the linear path's flow and the VP path's flow sampled with 1 to 8 Euler calls
from the same noise."""
import _path  # noqa: F401
import torch
from s04_cfm import trained
from s07_sample import quality, sample

noise = torch.randn(4000, 2, generator=torch.Generator().manual_seed(1))
for path in ("linear", "vp"):
    model, _ = trained(path=path)
    for calls in (1, 2, 4, 8):
        print(f"{path:6s} path, {calls} Euler calls: {quality(sample(model, noise, calls))}")
