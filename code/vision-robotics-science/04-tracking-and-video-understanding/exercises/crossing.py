"""Exercise 3: how far a ball of radius r moves before its box no longer overlaps the last one:
IoU of a 2r x 2r box with itself shifted by v pixels."""
from lab.detection import iou

for r in (4.0,):
    for v in (1, 2, 4, 6, 8, 10):
        a = [0, 0, 2 * r, 2 * r]
        b = [v, 0, 2 * r + v, 2 * r]
        print(f"radius {r:.0f}, {v:2d} pixels per frame: IoU {iou(a, b)[0, 0]:.3f},"
              f" formula (2r - v) / (2r + v) = {max(0.0, (2 * r - v) / (2 * r + v)):.3f}")
