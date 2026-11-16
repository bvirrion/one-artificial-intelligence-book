"""Stage 2: the labels the shop already has, offers taken or not, and their position
bias (chapter 28)."""
import numpy as np
from subshop import CUT, EXAM, K, logged

users, wanted, day, slates, explored, taken = logged()
reached = np.arange(K)[None, :] <= np.where(taken >= 0, taken, K - 1)[:, None]
print(f"{len(users):,} out-of-stock events logged on days 0-{CUT - 1}, "
      f"{explored.sum():,} of them exploring; a substitute taken in "
      f"{np.mean(taken >= 0):.3f}")
print("slot  taken in   a slot reached is taken: old rule  exploring  ratio")
base = None
for k in range(K):
    rate = [np.mean(taken[m & reached[:, k]] == k) for m in (~explored, explored)]
    base = rate[1] if base is None else base
    print(f"{k + 1:4d} {np.mean(taken == k):9.3f} {rate[0]:34.3f} {rate[1]:10.3f}"
          f" {rate[1] / base:6.2f}")
print(f"chapter 16's examination: {', '.join(f'{e:.2f}' for e in EXAM)}")
print(f"training examples: {reached.sum():,} slots reached, "
      f"{np.sum(taken >= 0):,} taken")
