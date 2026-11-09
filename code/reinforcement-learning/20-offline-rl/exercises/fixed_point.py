"""Exercise 4: CQL's one-state update with mu the softmax of Q itself, iterated to its fixed point, against
the one-step formula of s05 that takes mu as given."""
import numpy as np

target, beta = np.array([1.0, 1.2]), np.array([0.9, 0.1])
for alpha in (0.0, 0.01, 0.05, 0.2, 1.0):
    q = target.copy()
    for _ in range(10_000):
        mu = np.exp(q - q.max())
        mu /= mu.sum()
        q = 0.5 * q + 0.5 * (target - alpha * (mu / beta - 1))
    print(f"alpha {alpha:4.2f}: fixed point Q {q.round(4)}, softmax {mu.round(3)}; greedy {q.argmax()}")
for alpha in np.arange(0.0, 0.2, 0.001):
    q = target.copy()
    for _ in range(5000):
        mu = np.exp(q - q.max())
        mu /= mu.sum()
        q = 0.5 * q + 0.5 * (target - alpha * (mu / beta - 1))
    if q.argmax() == 0:
        print(f"the greedy action turns to the logged one at alpha {alpha:.3f}")
        break
