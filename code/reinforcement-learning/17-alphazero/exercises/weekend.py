"""The weekend problem: PUCT by hand, the loss and its gradient, and the search-policy improvement test."""
import math

import numpy as np

C = 1.5
print("Part I: four children, all unvisited; priors and the value each one's evaluation returns, for the mover")
P = {"a": 0.4, "b": 0.3, "c": 0.2, "d": 0.1}
V = {"a": 0.0, "b": 0.5, "c": -0.2, "d": 0.8}
N, W = dict.fromkeys(P, 0), dict.fromkeys(P, 0.0)
order = []
for n in range(1, 9):  # the root has been visited n times when the n-th selection is made (one for its expansion)
    score = {k: (W[k] / N[k] if N[k] else 0.0) + C * P[k] * math.sqrt(n) / (1 + N[k]) for k in P}
    pick = max(score, key=score.get)
    order.append(pick)
    N[pick] += 1
    W[pick] += V[pick]
    if n <= 3:
        print(f"  selection {n}: scores " + " ".join(f"{k} {s:+.3f}" for k, s in score.items()) + f"; picks {pick}")
print("  first eight selections:", " ".join(order), "; visits", N)


def first_visit_of_d(pd):
    """The selection at which d is first chosen, with d's prior pd and the others scaled to sum to 1 - pd."""
    prior = {k: (pd if k == "d" else P[k] * (1 - pd) / 0.9) for k in P}
    n_, w_ = dict.fromkeys(P, 0), dict.fromkeys(P, 0.0)
    for n in range(1, 9):
        score = {k: (w_[k] / n_[k] if n_[k] else 0.0) + C * prior[k] * math.sqrt(n) / (1 + n_[k]) for k in P}
        pick = max(score, key=score.get)
        if pick == "d":
            return n
        n_[pick] += 1
        w_[pick] += V[pick]
    return None


pd = next(x / 100 for x in range(10, 100) if first_visit_of_d(x / 100) is not None)
print(f"  the smallest prior (in hundredths) that gets d selected within eight: {pd:.2f}, at selection "
      f"{first_visit_of_d(pd)}, the others scaled to sum to {1 - pd:.2f}")

print("Part II: the loss for one example")
logits, v, pi, z = np.array([1.0, 0.0, -1.0]), 0.2, np.array([0.7, 0.3, 0.0]), 1.0
p = np.exp(logits) / np.exp(logits).sum()
print(f"  p = {np.round(p, 3)}; value term (z - v)^2 = {(z - v) ** 2:.3f}; policy term -pi . log p = "
      f"{-(pi * np.log(p)).sum():.3f}; its gradient in the logits p - pi = {np.round(p - pi, 3)}")
print(f"  the policy term's minimum, the entropy of pi: {-(pi[pi > 0] * np.log(pi[pi > 0])).sum():.3f}")

print("Part III: the improvement test")
q = np.array([0.0, 1.0, -1.0, -1.0])  # the solver's value of each move, for the mover
for name, prior, visits in (("search helps", [0.25, 0.25, 0.25, 0.25], [10, 30, 5, 5]),
                            ("search hurts", [0.10, 0.60, 0.20, 0.10], [5, 10, 30, 5])):
    prior, visits = np.array(prior), np.array(visits, dtype=float)
    pv = visits / visits.sum()
    print(f"  {name}: E_prior[q] = {prior @ q:+.3f}, E_visits[q] = {pv @ q:+.3f}, difference {(pv - prior) @ q:+.3f}")
print("  from the chapter's run: trained net, 50 simulations: +0.152 -> +0.384, better on 95 and worse on 5 of 100")
