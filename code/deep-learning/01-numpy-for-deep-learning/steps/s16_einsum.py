import time

import numpy as np

rng = np.random.default_rng(0)
a, b = rng.normal(size=(2, 4096, 256))
M = rng.normal(size=(256, 256))

ways = {
    "einsum": lambda: np.einsum("ni,ij,nj->n", a, M, b),
    "einsum, optimize": lambda: np.einsum("ni,ij,nj->n", a, M, b, optimize=True),
    "matmul": lambda: ((a @ M) * b).sum(axis=1),
    "tensordot": lambda: (np.tensordot(a, M, axes=1) * b).sum(axis=1),
}
results = {}
for name, f in ways.items():
    start = time.perf_counter()
    results[name] = f()
    print(f"{name:18s} {time.perf_counter() - start:.3f} s")
first = results["matmul"]
print("all agree:", all(np.allclose(first, r) for r in results.values()))
