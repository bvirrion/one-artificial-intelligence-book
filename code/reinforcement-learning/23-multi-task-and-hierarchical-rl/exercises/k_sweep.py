"""Exercise 4: the future strategy at 20 bits with k = 1, 4 and 16 (about 35 s a run)."""
from functools import partial

from _load import load

ns = load("s06_future.py")
for k in (1, 4, 16):
    net = ns["train"](20, store=partial(ns["store_future"], k=k))
    print(f"k = {k:2d}: success {ns['success'](net, 20):.3f}; rewarded transitions {net.rewards_seen:,}; share of the "
          f"replay with the episode's own goal 1/(1 + k) = {1 / (1 + k):.2f}")
