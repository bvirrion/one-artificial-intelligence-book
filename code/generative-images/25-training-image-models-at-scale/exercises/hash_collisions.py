"""How often the average hash merges different Fashion-MNIST images, at 8 x 8 and 16 x 16."""
from collections import Counter

import _path  # noqa: F401
from s01_ema import TRAIN_X
from s06_dedup import average_hash

for size in (8, 16):
    for n in (5000, 60_000):
        counts = Counter(average_hash(TRAIN_X[:n], size))
        merged = sum(c - 1 for c in counts.values() if c > 1)
        print(f"{size:2} x {size:2}, {n:6,} images: {len(counts):6,} distinct hashes,"
              f" {merged:6,} merged into another")
