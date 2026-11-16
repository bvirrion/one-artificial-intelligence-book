"""The red sphere is shiny: its highlight moves with the viewer. The field with and without
the view direction as an input, on the held-out views and on their highlight pixels (where
the image is brighter than the same scene without shine)."""
import numpy as np
from lab.camera import Scene
from nerf import SCENE, cameras, psnr, render, trained, views

held = cameras(held_out=True)
truth = views(held)
matte = Scene(spheres=[(c, r, rgb, 0.0) for c, r, rgb, _ in SCENE.spheres],
              boxes=SCENE.boxes, floor=False)
shine = (truth - views(held, matte)).max(1) > 0.05                   # (5, 32, 32)
print(f"highlight pixels: {shine.sum()} of {shine.size}")
models = {"position only": trained(L=6), "with direction": trained(L=6, view=True)}
for name, model in models.items():
    out = np.stack([render(model, c) for c in held])
    err = ((out - truth) ** 2).mean(1)
    print(f"{name:>14}: PSNR {psnr(out, truth):.1f} dB;"
          f" on the highlights {10 * np.log10(1 / err[shine].mean()):.1f} dB")
