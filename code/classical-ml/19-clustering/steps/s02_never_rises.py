import numpy as np
from s01_lloyd import lloyd

rng = np.random.default_rng(0)
runs, steps = 0, 0
for _ in range(200):  # generated: 200 random clouds, each with a random k and random starting points
    X = rng.normal(size=(int(rng.integers(20, 200)), 2)) * rng.uniform(0.5, 3, 2)
    k = int(rng.integers(2, 8))
    _, _, history = lloyd(X, X[rng.choice(len(X), k, replace=False)])
    assert all(b <= a + 1e-9 for a, b in zip(history, history[1:], strict=False)), history
    runs, steps = runs + 1, steps + len(history) - 1
print(f"{runs} runs, {steps} iterations: inertia never rose")
