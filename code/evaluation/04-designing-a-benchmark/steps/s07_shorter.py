import numpy as np
from bench import benchmark
from population import matrix, population
from scipy.stats import spearmanr

models = population()
X = matrix(benchmark(seed=1), models)
Y = matrix(benchmark(seed=2), models)
rng = np.random.default_rng(0)
for k in (25, 50, 100, 200, 400):  # a benchmark of k items, drawn twice from the 400
    r = [spearmanr(X[:, rng.choice(400, k, replace=False)].mean(1),
                   Y[:, rng.choice(400, k, replace=False)].mean(1))[0] for _ in range(500)]
    print(f"{k:3} items: test-retest rank correlation mean {np.mean(r):.3f}"
          f"  one draw in ten below {np.quantile(r, 0.1):.3f}")
