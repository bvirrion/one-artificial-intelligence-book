"""200 random 3D Gaussians drawn from one of chapter 9's cameras, timed against its NeRF."""
import time

import numpy as np
import splats
import torch
from splats import nerf

torch.set_num_threads(1)
torch.manual_seed(0)
model = splats.Splats(splats.initial_points("random", 200, seed=0), scale=0.15)
with torch.no_grad():
    model.colour_logit.normal_(0, 1.5)
    model.opacity_logit.normal_(1, 1)
cam = nerf.cameras()[0]


def per_image(draw, repeats):
    times = []
    for _ in range(repeats):
        begin = time.perf_counter()
        with torch.no_grad():
            image = draw()
        times.append(time.perf_counter() - begin)
    return image, 1000 * float(np.median(times))


image, ms = per_image(lambda: model.render(cam), 20)
print(f"splats: image {tuple(image.shape)}, values {image.min():.2f} to {image.max():.2f}")
field = nerf.Field(6, False)                       # its time does not depend on its weights
_, nerf_ms = per_image(lambda: nerf.render(field, cam, n=48), 5)
count = sum(p.numel() for p in model.parameters())
print(f"200 splats: {ms:.1f} ms per image, {count} numbers")
print(f"NeRF, 48 samples per ray: {nerf_ms:.0f} ms per image, "
      f"{sum(p.numel() for p in field.parameters())} numbers")
print(f"ratio {nerf_ms / ms:.0f}")
