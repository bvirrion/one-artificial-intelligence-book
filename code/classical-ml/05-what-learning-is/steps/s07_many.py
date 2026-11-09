from collections import Counter

import numpy as np
from s06_validation import choose_degree, sample

rng = np.random.default_rng(2)
chosen = Counter(choose_degree(*sample(30, rng))[0] for _ in range(200))
print("chosen degree over 200 datasets of 30 points:")
for degree in sorted(chosen):
    print(f"{degree:3d} {chosen[degree]:4d}")
