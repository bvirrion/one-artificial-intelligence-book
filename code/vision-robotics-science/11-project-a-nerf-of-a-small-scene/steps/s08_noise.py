"""The passing configuration trained on poses each turned by one degree: the images are
the same, only the poses the trainer believes have moved; nothing reports an error."""
import numpy as np
from acceptance import check
from roomnerf import F, held_out, psnr, render, trained, views

ring = held_out()["ring"]
truth = views(ring)
print(f"one degree moves a pixel by {F * np.tan(np.radians(1)):.2f} px at the image centre")
for name, change in (("exact poses", {}), ("poses off by 1 degree", {"noise": 1.0})):
    model = trained(high=20, grid=True, steps=15000, **change)
    held = np.mean([psnr(render(model, c, model.grid), v)
                    for c, v in zip(ring, truth, strict=True)])
    above, passed = check(model, model.seconds)
    print(f"{name}: last batch {model.history[-1][1]:.1f} dB, ring {held:.1f} dB, "
          f"above {above:.1f} dB: {'PASS' if passed else 'FAIL'}")
    print(f"  {model.seconds / 60:.1f} min, {model.history[-1][5]:.0%} of cells occupied")
