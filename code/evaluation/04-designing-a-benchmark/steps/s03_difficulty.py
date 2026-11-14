import numpy as np
from bench import KINDS, benchmark
from population import matrix, population

suite = benchmark(seed=1)
X = matrix(suite, population())  # 12 models by 400 items, 1 where the model passes
p = X.mean(axis=0)  # each item's difficulty: the share of the 12 models that pass it
print(f"no model passes {np.sum(p == 0)} items; every model passes {np.sum(p == 1)}")
print(f"items that cannot tell two of these models apart: {np.mean((p == 0) | (p == 1)):.3f}")
kinds = np.array([it.meta["kind"] for it in suite.items])
for k in KINDS:
    q = p[kinds == k]
    print(f"{k:<12} mean difficulty {q.mean():.2f}  passed by none {np.sum(q == 0):2}"
          f"  by all {np.sum(q == 1):2}")
