"""Exercise 8: the bias of treating a time limit as a real end, computed without any sampling."""
import numpy as np
from common import functions

f = functions()
P, r = f["arrays"](0.1)
gamma = 0.99
policy = f["to_far"]()
states = np.arange(25)
P_pi, r_pi = P[states, policy], r[states, policy]
v = f["evaluate"](P, r, policy, gamma)
print("limit  as final      true - as final    gamma^L E[V(s_L), alive]")
for limit in (4, 8, 12, 20, 40):
    d = np.zeros(25)
    d[f["START"]] = 1.0
    total = 0.0
    for t in range(limit):
        total += gamma**t * d @ r_pi
        d = d @ P_pi
    print(f"{limit:5d} {total:9.3f} {v[f['START']] - total:18.3f} {gamma**limit * d @ v:24.3f}")
