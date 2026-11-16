"""Weekend problem: models of three widths and three training lengths: the loss on a fixed
batch, the floor, the field's error against the exact velocity, and the samples."""
import _path  # noqa: F401
import torch
from s04_cfm import trained
from s05_floor import batch, marginal_velocity
from s07_sample import quality, sample

xt, t, v = batch(200000, 9)
star = marginal_velocity(xt, t).float()
floor = float(((v - star) ** 2).mean())
print(f"floor {floor:.4f}")
noise = torch.randn(4000, 2, generator=torch.Generator().manual_seed(1))
for width, steps in ((128, 250), (128, 1000), (32, 4000), (128, 4000), (512, 4000)):
    model, _ = trained(steps=steps, width=width)
    with torch.no_grad():
        out = model(xt, t)
    loss, err = float(((out - v) ** 2).mean()), float(((out - star) ** 2).mean())
    print(f"width {width:3d}, {steps:4d} steps: loss {loss:.4f}, gap {loss - floor:.4f},"
          f" field error {err:.4f}; 100 calls: {quality(sample(model, noise, 100))}")
