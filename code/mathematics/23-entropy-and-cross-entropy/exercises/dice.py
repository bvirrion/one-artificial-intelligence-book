"""Exercise: two dice, as a pair and as a sum."""
from collections import Counter
from itertools import product

import numpy as np


def bits(p):
    p = np.asarray(p, dtype=float)
    return -(p * np.log2(p)).sum()


pairs = list(product(range(1, 7), repeat=2))
sums = Counter(a + b for a, b in pairs)
print(f"one die {bits([1 / 6] * 6):.4f}   the pair {bits([1 / 36] * 36):.4f}   "
      f"the sum {bits([c / 36 for c in sums.values()]):.4f} bits")
print(f"the pair given the sum: {bits([1 / 36] * 36) - bits([c / 36 for c in sums.values()]):.4f} bits")
