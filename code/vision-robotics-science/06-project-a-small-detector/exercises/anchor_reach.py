"""Exercise 5: how well the anchors fit the objects: each true box's best IoU with any anchor,
for the 8 x 8 and the 16 x 16 grid; the share whose best anchor reaches 0.5, by size slice."""
import _load  # noqa: F401
import numpy as np
from lab.detection import iou
from smalldet import anchors, test_set

test = test_set()
for grid in (8, 16):
    a = anchors(grid)
    for size in ("small", "large"):
        best = np.concatenate([iou(s.boxes, a).max(1) for s in test if s.slice["size"] == size])
        print(f"grid {grid:2d}, {size}: best anchor IoU median {np.median(best):.2f};"
              f" reaching 0.5: {np.mean(best >= 0.5):.0%}")
