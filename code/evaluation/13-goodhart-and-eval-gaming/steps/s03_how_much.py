import math

import numpy as np
from board import compete, leader, world

ROUNDS = (1, 10, 50)
print("test items  leader's test minus population score, mean of 10 worlds (bound)")
print("            " + "".join(f"{20 * r:>18}" for r in ROUNDS))
for n in (250, 500, 1000, 4000):
    boards = [compete(world(seed, n_test=n)) for seed in range(10)]
    cells = []
    for r in ROUNDS:
        gap = np.mean([leader(b, r)[1] - leader(b, r)[3] for b in boards])
        bound = math.sqrt(math.log(2 * 20 * r / 0.05) / (2 * n))   # k fixed models, 95%
        cells.append(f"{gap:+.3f} ({bound:.3f})")
    print(f"{n:>10}  " + "".join(f"{c:>18}" for c in cells))
