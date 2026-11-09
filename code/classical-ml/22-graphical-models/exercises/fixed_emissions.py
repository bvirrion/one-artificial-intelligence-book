"""Exercise 8: Baum-Welch with the faces' tables fixed at the truth: only the transitions are learned."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s06_casino import A as TRUE_A  # noqa: E402
from s06_casino import B as TRUE_B  # noqa: E402
from s12_baum_welch import e_step, sample  # noqa: E402


def main(iters=300, tol=1e-6):
    x, _ = sample(5000, seed=1)
    start, A = np.array([0.5, 0.5]), np.array([[0.8, 0.2], [0.2, 0.8]])
    history = []
    for _ in range(iters):
        gamma, xi, ll = e_step(x, start, A, TRUE_B)
        history.append(ll)
        if len(history) > 1 and history[-1] - history[-2] < tol:
            break
        start, A = gamma[0], xi / xi.sum(1, keepdims=True)
    return len(history), round(history[-1], 2), np.round(A, 3).tolist(), TRUE_A.tolist()


if __name__ == "__main__":
    print(main())
