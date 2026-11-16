"""Exercise 5: after training on the ring, how invertible is the flow in float32, and where?"""
import _path  # noqa: F401
import torch
from lab.toy2d import mixture
from s06_stack import Flow, fit

flow = fit(Flow(), mixture("ring8").sample(4000, torch.Generator().manual_seed(0)))
axis = torch.linspace(-3, 3, 121)
grid = torch.stack(torch.meshgrid(axis, axis, indexing="xy"), -1).reshape(-1, 2)
with torch.no_grad():
    z, logdet = flow.to_base(grid)
    back = z
    for layer in reversed(flow.layers):
        back = layer.inverse(back)
error = (back - grid).norm(dim=1)
print(f"round-trip error on a 121 x 121 grid: median {error.median():.1e}, largest {error.max():.1e}")
centre = grid.norm(dim=1) < 1.0
print(f"log |det| inside radius 1: from {logdet[centre].min():.1f} to {logdet[centre].max():.1f};"
      f" elsewhere from {logdet[~centre].min():.1f} to {logdet[~centre].max():.1f}")
