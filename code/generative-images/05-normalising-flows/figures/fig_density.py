"""The flow's learned log-density on a 200 x 200 grid, for the moons and the ring, as PNG images."""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab.toy2d import mixture  # noqa: E402
from s06_stack import Flow, fit  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
axis = torch.linspace(-3, 3, 200)
grid = torch.stack(torch.meshgrid(axis, axis.flip(0), indexing="xy"), -1).reshape(-1, 2)  # top row first
for name in ("moons", "ring8"):
    flow = fit(Flow(), mixture(name).sample(4000, torch.Generator().manual_seed(0)))
    with torch.no_grad():
        log_p = flow.log_prob(grid).view(200, 200)
    shade = ((log_p.clamp(min=np.log(1e-4)) - np.log(1e-4)) / (log_p.max() - np.log(1e-4))).numpy()
    Image.fromarray((255 * (1 - shade)).round().astype(np.uint8)).save(OUT / f"density_{name}.png")
    print(name, f"max density {log_p.exp().max():.3f}")
