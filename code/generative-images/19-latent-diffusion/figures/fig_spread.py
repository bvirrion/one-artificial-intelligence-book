"""Each latent channel's mean and standard deviation, before and after the scale factor."""
import csv

from _common import OUT
from s02_first_stage import latents
from s05_scale import SCALE

z = latents()
with open(OUT / "spread.csv", "w", newline="", encoding="utf8") as f:
    w = csv.writer(f)
    w.writerow(["channel", "mean", "std", "scaled_mean", "scaled_std"])
    for c in range(z.shape[1]):
        zc = z[:, c]
        w.writerow([c, f"{zc.mean():.4f}", f"{zc.std():.4f}",
                    f"{zc.mean() * SCALE:.4f}", f"{zc.std() * SCALE:.4f}"])
print("written")
