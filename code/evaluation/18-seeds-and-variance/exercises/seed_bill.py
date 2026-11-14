"""Weekend problem: the warm-up's paired difference, 100 seeds x 300 images, split into a seed
part, an image part and the rest; then the seeds needed to resolve a stated effect with 80%
power, on this validation set and on new digits with 300 or 1,200 images."""
import sys
from math import ceil
from pathlib import Path
from statistics import NormalDist

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from digits import CONTROL, RECIPE, runs, same  # noqa: E402

new = np.array([[c == "1" for c in b] for b in runs(RECIPE, same(100))], dtype=float)
old = np.array([[c == "1" for c in b] for b in runs(CONTROL, same(100))], dtype=float)
d = 100 * (new - old)  # points; rows are seeds, columns images
n, m = d.shape
rest = ((d - d.mean(1, keepdims=True) - d.mean(0, keepdims=True) + d.mean()) ** 2).sum()
rest /= (n - 1) * (m - 1)
seed = max(0.0, (m * d.mean(1).var(ddof=1) - rest) / m)
image = max(0.0, (n * d.mean(0).var(ddof=1) - rest) / n)
print(f"variance of one seed on one image: seed {seed:.2f}, image {image:.1f}, "
      f"rest {rest:.1f}")
z2 = (NormalDist().inv_cdf(0.975) + NormalDist().inv_cdf(0.8)) ** 2


def seeds_needed(effect, images, new_images):
    """Seeds for 80% power; None when even infinitely many seeds are not enough."""
    floor = image / images if new_images else 0.0
    room = effect ** 2 / z2 - floor
    return ceil((seed + rest / images) / room) if room > 0 else None


print(f"{'effect':>6}{'this set':>10}{'new, 300':>10}{'new, 1200':>11}{'image share':>13}")
for effect in (0.1, 0.2, 0.27, 0.5):
    cells = [seeds_needed(effect, 300, False), seeds_needed(effect, 300, True),
             seeds_needed(effect, 1200, True)]
    k = cells[2]
    share = f"{(image / 1200) / (image / 1200 + (seed + rest / 1200) / k):.0%}" if k else "-"
    print(f"{effect:>6.2f}" + "".join(f"{c if c else 'never':>{w}}"
                                      for c, w in zip(cells, (10, 10, 11), strict=True))
          + f"{share:>13}")
