"""Exercise 3: DP-SGD on the digits at noise multiplier 1, with the clipping norm from 0.1 to 10. The accountant's
epsilon does not depend on the clip; the test accuracy does."""
import math

import _path  # noqa: F401
from digits import accuracy, train_dp
from lab.dp import rdp_epsilon

eps = rdp_epsilon(64 / 1437, 1.0, math.ceil(30 * 1437 / 64), 1e-5)[0]
print(f"epsilon {eps:.2f} for every clip")
for clip in (0.1, 0.3, 1.0, 3.0, 10.0):
    same_lr, scaled = accuracy(train_dp(1.0, clip=clip)), accuracy(train_dp(1.0, clip=clip, lr=0.5 / clip))
    print(f"clip {clip:>4}: test accuracy {same_lr:.3f}; with lr {0.5 / clip:.3g}, so that a clipped step"
          f" is as long as at clip 1: {scaled:.3f}")
