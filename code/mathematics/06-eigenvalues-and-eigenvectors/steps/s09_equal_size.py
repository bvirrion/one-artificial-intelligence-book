"""Two eigenvalues of the same size, and a loop that waits for the direction to settle."""
import numpy as np

A = np.array([[0.0, 1.0],
              [1.0, 0.0]])
print("eigenvalues:", np.linalg.eigvalsh(A))
v = np.array([1.0, 0.0])
budget = 100_000
for k in range(1, budget + 1):
    new = A @ v
    new = new / np.linalg.norm(new)
    if np.linalg.norm(new - v) < 1e-9:
        print("settled at step", k)
        break
    if k <= 4:
        print("step", k, new)
    v = new
else:
    print("no convergence after", budget, "steps; the gap is still", np.linalg.norm(new - A @ new))
