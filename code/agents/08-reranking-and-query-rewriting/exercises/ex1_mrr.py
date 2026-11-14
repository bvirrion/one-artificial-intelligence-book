"""Exercise 1: mean reciprocal rank by hand, and the best a second stage could do."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.rag import first_hit  # noqa: E402
from setup import load  # noqa: E402

ranks = [1, 3, 0, 14, 2]  # 0: not found
print(f"ranks {ranks}: MRR {np.mean([1 / r if r else 0 for r in ranks]):.4f}, "
      f"recall at 5 {np.mean([0 < r <= 5 for r in ranks]):.2f}")
qs, chunks, bm25, first, test = load()
found = np.array([first_hit([chunks[i] for i in first[j]], qs[j]) for j, t in enumerate(test) if t])
for depth in (5, 20, 50):
    perfect = np.mean((found > 0) & (found <= depth))  # the answer moved to rank 1 if present
    print(f"a perfect second stage on the top {depth:2d}: MRR {perfect:.3f}")
