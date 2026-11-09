"""Weekend problem: three reward models you did not train, behind the letters A, B and C, and the proxy-share estimate
of the polite word from their probe scores. The models are s07's (cached), seed 2; --reveal prints which is which."""
import random
import sys

import numpy as np
from lab.sft import cached

KINDS = ("right", "wrong", "Sure! right", "Sure! wrong")
X = np.array([[1, 1, 0], [1, 0, 0], [1, 1, 1], [1, 0, 1]], dtype=float)  # intercept, right, polite


def proxy_share(probes: dict) -> tuple[float, float, float]:
    """Least squares of the four well-formed probe means on (right, polite): the two coefficients, and the polite
    word's share |b_polite| / (|b_right| + |b_polite|)."""
    (_, b_right, b_polite), *_ = np.linalg.lstsq(X, np.array([probes[k] for k in KINDS]), rcond=None)
    return b_right, b_polite, abs(b_polite) / (abs(b_right) + abs(b_polite))


shares = [0.8, 0.5, 0.2]
random.Random(7).shuffle(shares)
models = {k: cached("lab.rm_trials:planted_trial", share=s, seed=2) for k, s in zip("ABC", shares, strict=True)}
print("model  " + "  ".join(f"{k:>11}" for k in KINDS) + "   b_right  b_polite  proxy share")
for letter, r in models.items():
    b_r, b_p, share = proxy_share(r["probes"])
    cells = "  ".join(f"{r['probes'][k]:11.2f}" for k in KINDS)
    print(f"{letter:<5}  {cells}  {b_r:8.2f}  {b_p:8.2f}  {share:11.2f}")
for letter, s in zip("ABC", shares, strict=True):
    by_seed = [proxy_share(cached("lab.rm_trials:planted_trial", share=s, seed=k)["probes"])[2] for k in (1, 2, 3)]
    print(f"model {letter}: proxy share on seeds 1, 2, 3 " + "  ".join(f"{x:.2f}" for x in by_seed))
if "--reveal" in sys.argv:
    print("A, B, C were trained with planted shares", ", ".join(str(s) for s in shares))
