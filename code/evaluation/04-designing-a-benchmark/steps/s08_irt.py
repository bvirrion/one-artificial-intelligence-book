import numpy as np
from bench import benchmark
from irt import fit_2pl
from population import matrix, population

suite, models = benchmark(seed=1), population()
X = matrix(suite, models)
theta, a, b = fit_2pl(X)
for i in np.argsort(-theta):
    print(f"{models[i].name:<7} ability {theta[i]:+.2f}  score {X[i].mean():.3f}")
live = (X.mean(0) > 0) & (X.mean(0) < 1)
print(f"items that rank models: a from {a[live].min():.2f} to {a[live].max():.2f}, "
      f"b from {b[live].min():+.2f} to {b[live].max():+.2f}")
print(f"items no model passes: mean b {b[X.mean(0) == 0].mean():+.2f}, held by the prior")
