"""Where the first run's error is: PSNR over the pixels of each surface, in a held-out ring
view and in the view from above, and each surface's share of the view's squared error."""
import numpy as np
from roomnerf import SURFACES, held_out, render, surfaces, trained, views

model = trained()
rows = {}
for name, cams in held_out().items():
    cam, truth = cams[0], views(cams[:1])[0]
    err, label = ((render(model, cam) - truth) ** 2).mean(0), surfaces(cam)
    rows[name] = [((label == k).sum(), err[label == k].mean(),
                   err[label == k].sum() / err.sum()) for k in range(len(SURFACES))]
print(f"{'surface':<12}" + "".join(f"{h:>10}" for h in ("ring px", "ring dB", "share",
                                                          "above px", "above dB", "share")))
for k, surface in enumerate(SURFACES):
    cells = "".join(f"{n:>10}{10 * np.log10(1 / e):>10.1f}{s:>10.0%}"
                    for n, e, s in (rows["ring"][k], rows["above"][k]))
    print(f"{surface:<12}{cells}")
