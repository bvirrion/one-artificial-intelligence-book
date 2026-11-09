"""Weekend problem: the pricing duel. Best responses, the equilibrium, six steps of fictitious play, and regret matching
for 1,000 rounds with its regret table."""
from fractions import Fraction as F

import numpy as np
from _load import load

ns = load("s05_lp.py")
DUEL = np.array([[0, 2, -1], [-2, 0, 3], [1, -3, 0]], float)  # low, middle, high price; share moved to the row shop
for q in ([1 / 3, 1 / 3, 1 / 3], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]):
    print(f"against {np.round(q, 3)}: row payoffs {DUEL @ np.array(q)}")
p, v = ns["solve"](DUEL)
print(f"equilibrium {np.round(p, 4)}, value {round(v, 10) + 0.0:+.4f}; exact check:",
      [sum(F(x) * F(y) for x, y in zip((F(1, 2), F(1, 6), F(1, 3)), DUEL[:, j], strict=True)) for j in range(3)])

# fictitious play by hand: both start on low; simultaneous best responses to the counts, ties to the lower price
cp, cq = np.array([1, 0, 0]), np.array([1, 0, 0])
for t in range(1, 7):
    i, j = int((DUEL @ cq).argmax()), int((cp @ DUEL).argmin())
    print(f"step {t}: counts {cp} and {cq}; row values {DUEL @ cq}, column values {cp @ DUEL}; play {i} and {j}")
    cp[i] += 1
    cq[j] += 1
print(f"after 6 steps: mixtures {cp}/7 and {cq}/7, "
      f"exploitability {ns['exploitability'](DUEL, cp / 7, cq / 7):.4f}")

# regret matching for both players, expected payoffs, 1,000 rounds
T, rp, rq, sp, sq, played = 1000, np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), 0.0
for _ in range(T):
    p = np.maximum(rp, 0) / np.maximum(rp, 0).sum() if np.maximum(rp, 0).sum() > 0 else np.full(3, 1 / 3)
    q = np.maximum(rq, 0) / np.maximum(rq, 0).sum() if np.maximum(rq, 0).sum() > 0 else np.full(3, 1 / 3)
    u, w, value = DUEL @ q, -(p @ DUEL), p @ DUEL @ q
    rp, rq, sp, sq, played = rp + u - value, rq + w + value, sp + p, sq + q, played + value
print(f"after {T} rounds: row regrets {np.round(rp, 2)}, column regrets {np.round(rq, 2)}")
print(f"average payoff {played / T:+.4f}; max regrets / T: {rp.max() / T:.4f} and {rq.max() / T:.4f}, sum "
      f"{(rp.max() + rq.max()) / T:.4f}; "
      f"exploitability of the averages {ns['exploitability'](DUEL, sp / T, sq / T):.4f}")
print(f"average policies {np.round(sp / T, 3)} and {np.round(sq / T, 3)}")
