"""How many transitions does s08's memory hold, and how many of them pay anything?"""
import numpy as np
from common import functions

memory = functions("s08_blind_cliffwalk.py", "\n\ndef learn(")["memory"]
for n in (2, 4, 6, 8, 10):
    # an episode stops at its first "end" action, or after n moves: lengths 1..n
    expected = 2**n * sum(min(k, n) * (0.5**k if k < n else 0.5 ** (n - 1)) for k in range(1, n + 1)) + n
    stored = memory(n, np.random.default_rng(0))
    paying = int(((stored[:, 0] == n - 1) & (stored[:, 1] == 1)).sum())
    share = paying / len(stored)
    print(f"n = {n:2d}: expected {expected:7.1f}, stored {len(stored):5d}, paying {paying:3d}, share {share:.4f}")
