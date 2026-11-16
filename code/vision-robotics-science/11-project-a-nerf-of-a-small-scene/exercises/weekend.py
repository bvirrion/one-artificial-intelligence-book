"""Weekend problem: the coverage rule. The low ring raised to four heights (40 cameras, grid,
6,000 steps each); for each, the angle at which the ring looks down on the table top, and
the PSNR over the table top's pixels in the view from above; and the held-out ring, which
stays at the old height."""
import _load  # noqa: F401
import numpy as np
from roomnerf import TARGET, TOP, held_out, render, surfaces, trained, views

cam = held_out()["above"][0]
truth, label = views([cam])[0], surfaces(cam)
top = label == 2
for lift in (0.35, 0.8, 1.4, 2.2):
    model = trained(grid=True, steps=6000, **({"lift": lift} if lift != 0.35 else {}))
    angle = np.degrees(np.arctan2(TARGET[2] + lift - TOP, 3.0))
    err = ((render(model, cam, model.grid) - truth) ** 2).mean(0)
    print(f"ring {TARGET[2] + lift:.2f} m up, {angle:4.1f} deg above the top: from above, table top "
          f"{10 * np.log10(1 / err[top].mean()):.1f} dB, whole view {10 * np.log10(1 / err.mean()):.1f} dB;")
    print(f"  held-out ring {model.history[-1][3]:.1f} dB")
