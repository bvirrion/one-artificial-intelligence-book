"""The first run: 40 pictures from the ring, ch. 9's field, 3,500 steps of 512 rays; PSNR
on the training views, on four held-out ring views and on the acceptance view from above."""
import numpy as np
from acceptance import check
from roomnerf import cameras, held_out, psnr, render, trained, views

model = trained()
cams = cameras()
train = np.mean([psnr(render(model, c), v) for c, v in zip(cams, views(cams), strict=True)])
ring = held_out()["ring"]
held = np.mean([psnr(render(model, c), v) for c, v in zip(ring, views(ring), strict=True)])
score, passed = check(model, model.seconds)
print(f"{model.settings['steps']:,} steps in {model.seconds / 60:.1f} min")
print(f"training views {train:.1f} dB, held-out ring {held:.1f} dB, "
      f"from above {score:.1f} dB")
print(f"gap from the training views to the view from above: {train - score:.1f} dB")
print(f"acceptance: {'PASS' if passed else 'FAIL'}")
