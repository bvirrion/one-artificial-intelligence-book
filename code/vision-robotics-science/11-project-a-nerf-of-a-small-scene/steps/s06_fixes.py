"""Three fixes, each changed alone from the first run: a second ring of 20 cameras 2.2 m up,
fewer frequencies (L = 4), and a penalty on each ray's total weight."""
import numpy as np
from acceptance import check
from roomnerf import held_out, psnr, render, trained, views

ring = held_out()["ring"]
truth = views(ring)
print(f"{'run':<22}{'pictures':>9}{'minutes':>8}{'ring dB':>9}{'above dB':>10}")
for name, change in (("first run", {}), ("second ring", {"high": 20}),
                     ("L = 4", {"L": 4}), ("density penalty", {"reg": 1e-3})):
    model = trained(**change)
    s = model.settings
    held = np.mean([psnr(render(model, c), v) for c, v in zip(ring, truth, strict=True)])
    above, _ = check(model, model.seconds)
    n, minutes = s["low"] + s["high"], model.seconds / 60
    print(f"{name:<22}{n:>9}{minutes:>8.1f}{held:>9.1f}{above:>10.1f}")
