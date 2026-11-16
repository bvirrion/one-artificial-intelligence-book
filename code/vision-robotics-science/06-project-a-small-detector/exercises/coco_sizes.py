"""Exercise 2: the box areas of the two size slices, against COCO's small, medium and large
(areas below 32^2, between 32^2 and 96^2, above 96^2 pixels), in our 64-pixel images and
scaled to a 640-pixel image."""
import _load  # noqa: F401
import numpy as np
from smalldet import test_set

test = test_set()
for size in ("small", "large"):
    boxes = np.concatenate([s.boxes for s in test if s.slice["size"] == size])
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    lo, mid, hi = np.percentile(area, [5, 50, 95])
    scaled = area * 100                                     # 640 / 64 = 10 on each side
    shares = [np.mean(scaled < 32 ** 2), np.mean((scaled >= 32 ** 2) & (scaled < 96 ** 2)),
              np.mean(scaled >= 96 ** 2)]
    print(f"{size}: {len(area)} boxes; area 5/50/95 %: {lo:.0f} / {mid:.0f} / {hi:.0f} pixels;"
          f" at 640 pixels, COCO small/medium/large {shares[0]:.0%} / {shares[1]:.0%} / {shares[2]:.0%}")
