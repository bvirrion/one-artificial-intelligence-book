"""Exercise 1: the IoU of two boxes by hand, and how far one must slide for the IoU to reach 0.5."""
from lab.detection import iou

a, b = [0, 0, 8, 6], [4, 2, 12, 10]
inter = (8 - 4) * (6 - 2)
union = 8 * 6 + 8 * 8 - inter
print(f"intersection {inter}, union {union}, IoU {inter / union:.4f}; lab.detection.iou {iou(a, b)[0, 0]:.4f}")
for d in range(0, 11):
    v = iou([0, 0, 10, 10], [d, 0, 10 + d, 10])[0, 0]
    print(f"two 10 x 10 boxes {d} pixels apart side by side: IoU {v:.4f}")
print(f"IoU = (10 - d) / (10 + d) = 0.5 at d = {10 / 3:.3f}")
