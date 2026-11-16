"""Exercise 4: three tracks and two detections. The assignment on the 3 x 2 cost matrix, and on
the matrix padded to 3 x 3 with a constant column of zeros or of ones."""
import numpy as np
from lab.detection import hungarian

m = np.array([[0.70, 0.00], [0.05, 0.10], [0.00, 0.65]])   # track 1 has lost its ball
for name, cost in [("3 x 2", 1 - m), ("padded with 0", np.c_[1 - m, np.zeros(3)]),
                   ("padded with 1", np.c_[1 - m, np.ones(3)])]:
    rows, cols = hungarian(cost)
    real = [(int(r), int(c)) for r, c in zip(rows, cols, strict=True) if c < 2]
    print(f"{name:>13}: pairs kept {real}, IoUs {[float(m[r, c]) for r, c in real]}")
