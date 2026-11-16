"""Exercise 1: IoU and Dice of two small masks by hand, and Dice = 2 IoU / (1 + IoU) for any pair."""
import numpy as np

truth = np.zeros((6, 6), bool)
truth[1:5, 1:5] = True                     # a 4 x 4 square, 16 pixels
pred = np.zeros((6, 6), bool)
pred[2:6, 1:5] = True                      # the same square one row lower
inter, union = (truth & pred).sum(), (truth | pred).sum()
iou, dice = inter / union, 2 * inter / (truth.sum() + pred.sum())
print(f"intersection {inter}, union {union}, IoU {iou:.4f}, Dice {dice:.4f}")
print(f"2 IoU / (1 + IoU) = {2 * iou / (1 + iou):.4f}")
rng = np.random.default_rng(0)
worst = 0.0
for _ in range(1000):
    a, b = rng.random((2, 8, 8)) < rng.random(2)[:, None, None]
    if (a | b).any():
        i = (a & b).sum() / (a | b).sum()
        d = 2 * (a & b).sum() / (a.sum() + b.sum())
        worst = max(worst, abs(d - 2 * i / (1 + i)))
print(f"over 1000 random pairs, largest gap between Dice and 2 IoU / (1 + IoU): {worst:.1e}")
for i in (0.25, 0.5, 0.75, 0.9):
    print(f"IoU {i}: Dice {2 * i / (1 + i):.3f}")
