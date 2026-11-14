"""Exercise 8: five fresh draws of the recipe and five with every word from the held-out
list, each against the original draw: the mean change, and the change the words make."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from bench import benchmark  # noqa: E402
from population import matrix, population  # noqa: E402

models = population()
old = matrix(benchmark(seed=1), models).mean(axis=1)
gaps = []
for seed in (2, 3, 5, 6, 7):
    same = matrix(benchmark(seed=seed), models).mean(axis=1)
    new = matrix(benchmark(seed=seed, new_words=1.0, name="new"), models).mean(axis=1)
    gaps.append(np.mean(new - same))
    print(f"seed {seed}: drawn again {np.mean(same - old):+.3f}  new words {np.mean(new - old):+.3f}"
          f"  new words - drawn again {gaps[-1]:+.3f}")
print(f"mean effect of the words {np.mean(gaps):+.3f}, spread between seeds {np.std(gaps, ddof=1):.3f}")
