import numpy as np
from s06_casino import A as TRUE_A
from s06_casino import B as TRUE_B
from s06_casino import sample
from s12_baum_welch import baum_welch, e_step

x, z = sample(5000, seed=1)
rng = np.random.default_rng(0)
fits = []
for _ in range(5):  # five random starts; keep the best log-likelihood
    guess = np.array([0.5, 0.5]), rng.dirichlet([5, 5], 2), rng.dirichlet([5] * 6, 2)
    (start, A, B), history = baum_welch(x, *guess, iters=300)
    fits.append((history[-1], A, B))
print("final log-likelihoods of the starts:", sorted(round(f[0], 2) for f in fits))
ll, A, B = max(fits, key=lambda f: f[0])
order = np.argsort(B[:, 5])  # name the states: the one keener on 6 is "loaded"
A, B = A[np.ix_(order, order)], B[order]
moves = np.zeros((2, 2))
np.add.at(moves, (z[:-1], z[1:]), 1)
counted_A = moves / moves.sum(1, keepdims=True)  # what the labels would give, if we had them
counted_B = np.array([[np.mean(x[z == s] == k) for k in range(6)] for s in (0, 1)])
print("                       truth   Baum-Welch   counted with the true states")
for name, i, j, M in (("P(fair -> loaded)", 0, 1, "A"), ("P(loaded -> fair)", 1, 0, "A"), ("P(6 | fair)", 0, 5, "B"),
                      ("P(6 | loaded)", 1, 5, "B"), ("P(1 | loaded)", 1, 0, "B")):
    t, f, c = ((TRUE_A, A, counted_A) if M == "A" else (TRUE_B, B, counted_B))
    print(f"{name:20s} {t[i, j]:7.3f} {f[i, j]:12.3f} {c[i, j]:14.3f}")
truth_ll = e_step(x, np.array([2 / 3, 1 / 3]), TRUE_A, TRUE_B)[2]
print(f"log-likelihood: fitted {ll:.2f}, true tables {truth_ll:.2f}")
