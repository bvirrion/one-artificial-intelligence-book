"""Exercise 1: the episodes to the first reward under random play are geometric with p = 2^-N."""
import numpy as np
from _load import load

ns = load("s01_sea.py")
for N in (4, 10):
    p = 2.0**-N
    median = np.ceil(np.log(0.5) / np.log(1 - p))
    first = ns["deep_sea"](N, *ns["random_agent"](N, 2000), seeds=2000, cap=200_000)
    print(f"N {N:2d}: mean 1/p = {1 / p:.0f}, median {median:.0f}, standard deviation {np.sqrt(1 - p) / p:.0f}; "
          f"2,000 seeds: mean {first.mean():.1f}, median {np.median(first):.0f}")
print(f"chance that random play at N = 10 needs more than 3,000 episodes: {(1 - 2.0**-10) ** 3000:.3f}")
