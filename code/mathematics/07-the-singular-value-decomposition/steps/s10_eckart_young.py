"""Try to beat the truncation with a thousand competitors of the same rank."""
import numpy as np

rng = np.random.default_rng(3)
A = rng.normal(size=(30, 12)) * np.linspace(3, 0.2, 12)
U, S, Vh = np.linalg.svd(A, full_matrices=False)
k = 3
best = (U[:, :k] * S[:k]) @ Vh[:k]
best_error = np.linalg.norm(A - best)
print("truncation error:", best_error.round(6), " tail of S:", np.sqrt((S[k:] ** 2).sum()).round(6))

random_factors, nudged = [], []
for _ in range(1000):
    P = rng.normal(size=(30, k))
    Q, _ = np.linalg.qr(P)
    random_factors.append(np.linalg.norm(A - Q @ (Q.T @ A)))
    bad = U[:, :k] + 0.01 * rng.normal(size=(30, k))
    Q, _ = np.linalg.qr(bad)
    nudged.append(np.linalg.norm(A - Q @ (Q.T @ A)))
print("best of 1000 random subspaces:   ", min(random_factors).round(6))
print("best of 1000 nudged truncations: ", min(nudged).round(6))
print("how many beat the truncation:", sum(e < best_error for e in random_factors + nudged))
