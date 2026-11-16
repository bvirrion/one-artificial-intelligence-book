"""Exercise 5: the screen-space gradients densification reads. For 500 splats on the seen
surfaces, at the start and after the cached 3,000 steps: the mean gradient of each splat's
screen position over the 20 training views, its percentiles, and how many splats pass our
threshold of 3e-5 and the paper's 2e-4."""
import _load  # noqa: F401
import numpy as np
import torch
from splats import Splats, fitted, initial_points, nerf

cams = nerf.cameras()
target = torch.tensor(nerf.views(cams))
for name, model in (("start", Splats(initial_points("surface", 500, 0))),
                    ("after 3,000 steps", fitted(init="surface"))):
    acc = torch.zeros(len(model.means))
    for cam, view in zip(cams, target, strict=True):
        loss = ((model.render(cam) - view) ** 2).mean()
        model.zero_grad()
        loss.backward()
        acc += model.uv.grad.norm(dim=1)
    g = (acc / len(cams)).numpy()
    print(f"{name}: percentiles 50/90/99 {np.percentile(g, 50):.1e} {np.percentile(g, 90):.1e}"
          f" {np.percentile(g, 99):.1e}; above 3e-5: {(g > 3e-5).sum()}, above 2e-4: {(g > 2e-4).sum()}")
