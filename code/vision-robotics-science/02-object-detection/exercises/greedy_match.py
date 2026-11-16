"""Exercise 7: evaluation matches greedily by score; the best one-to-one matching can find more."""
import numpy as np
from lab.detection import hungarian, iou, match

gt = np.array([[0, 0, 10, 10], [6, 0, 16, 10]], float)
boxes = np.array([[3, 0, 13, 10], [0, 0, 10, 10]], float)   # the top box sits between the two
scores = np.array([0.9, 0.8])
print("IoU of each prediction with each truth:\n", iou(boxes, gt).round(3))
tp, order = match(boxes, scores, gt)
print("greedy by score: true positives", tp.tolist())
m = iou(boxes, gt)
r, c = hungarian(-np.where(m >= 0.5, m, 0))
print("best one-to-one:", [(int(i), int(j), round(float(m[i, j]), 3)) for i, j in zip(r, c, strict=True)],
      "true positives", int((m[r, c] >= 0.5).sum()))
