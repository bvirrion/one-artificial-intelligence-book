"""Exercise 3: the lock with four actions and three states, searched at random and systematically."""
import numpy as np
from _load import load

ns = load("s10_lock.py")
rng, A, H = np.random.default_rng(0), 4, 3
rand = np.mean([ns['random_search'](rng.integers(A, size=H), A, rng) for _ in range(2000)])
print(f"random: {rand:.1f} over 2,000 locks")
syst = np.mean([ns['systematic'](rng.integers(A, size=H), A) for _ in range(20000)])
print(f"systematic: {syst:.3f} over 20,000 locks")
