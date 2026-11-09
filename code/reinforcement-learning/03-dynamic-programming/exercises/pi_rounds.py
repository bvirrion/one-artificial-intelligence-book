"""Exercise 6: how many rounds policy iteration takes, against how many policies exist."""
import numpy as np
from common import functions

f = functions()
rng = np.random.default_rng(0)
counts = {}
for states in (10, 30, 100):
    rounds = []
    for _ in range(200 if states < 100 else 50):
        P = rng.dirichlet(np.ones(states), size=(states, 4))
        r = rng.uniform(0, 1, size=(states, 4))
        n = np.eye(4)[np.zeros(states, dtype=int)]
        v = None
        k = 0
        while True:
            P_pi, r_pi = (n[:, :, None] * P).sum(axis=1), (n * r).sum(axis=1)
            v = np.linalg.solve(np.eye(states) - 0.99 * P_pi, r_pi)
            new = np.eye(4)[(r + 0.99 * P @ v).argmax(axis=1)]
            k += 1
            if (new == n).all():
                break
            n = new
        rounds.append(k)
    counts[states] = rounds
    print(f"{states:4d} states: 4^{states} policies, rounds lowest {min(rounds)}, median {int(np.median(rounds))}, "
          f"highest {max(rounds)}")
