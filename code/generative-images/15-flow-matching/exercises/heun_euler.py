"""Exercise 6: Euler against Heun at equal calls on the ring, from 4 to 40 calls, against a
1,000-call Heun reference from the same noise."""
import _path  # noqa: F401
import torch
from s04_cfm import trained
from s07_sample import quality, sample

model, _ = trained()
noise = torch.randn(4000, 2, generator=torch.Generator().manual_seed(1))
ref = sample(model, noise, 500, heun=True)
for calls in (4, 8, 16, 40):
    e, h = sample(model, noise, calls), sample(model, noise, calls // 2, heun=True)
    err = [float((y - ref).norm(dim=1).mean()) for y in (e, h)]
    print(f"{calls:2d} calls: Euler error {err[0]:.4f}, {quality(e)}")
    print(f"          Heun  error {err[1]:.4f}, {quality(h)}")
