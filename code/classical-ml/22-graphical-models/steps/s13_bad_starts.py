import numpy as np
from s06_casino import sample
from s12_baum_welch import baum_welch

x, z = sample(5000, seed=1)
U, KEEN = [1 / 6] * 6, [0.15] * 5 + [0.25]
STARTS = {
    "the guess of s12": ([[0.8, 0.2], [0.2, 0.8]], [U, KEEN]),
    "labels swapped": ([[0.8, 0.2], [0.2, 0.8]], [KEEN, U]),
    "both dice alike": ([[0.8, 0.2], [0.2, 0.8]], [U, U]),
    "dice switch often": ([[0.2, 0.8], [0.8, 0.2]], [U, KEEN]),
}
for name, (A, B) in STARTS.items():
    (start, A, B), history = baum_welch(x, np.array([0.5, 0.5]), np.array(A), np.array(B), iters=500)
    rises = all(b >= a - 1e-9 for a, b in zip(history, history[1:], strict=False))
    print(f"{name:18s} {len(history):3d} iterations (limit 500), log-likelihood {history[-1]:.2f}, never fell: {rises}")
    print(f"{'':18s} P(6) per state {np.round(B[:, 5], 3).tolist()}, P(stay) {np.round(np.diag(A), 3).tolist()}")
