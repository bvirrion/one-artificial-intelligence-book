import numpy as np
from bench import benchmark
from population import matrix, population
from scipy.stats import spearmanr

models = population()
X = matrix(benchmark(seed=1), models)
Y = matrix(benchmark(seed=2), models)  # a second draw from the same recipe
odd, even = X[:, 0::2].mean(axis=1), X[:, 1::2].mean(axis=1)
print(f"split-half: rank correlation {spearmanr(odd, even)[0]:.3f} between the two halves")
print(f"test-retest: rank correlation {spearmanr(X.mean(1), Y.mean(1))[0]:.3f} between draws")
rx, ry = np.argsort(np.argsort(-X.mean(1))), np.argsort(np.argsort(-Y.mean(1)))
for m, a, b, sa, sb in zip(models, rx, ry, X.mean(1), Y.mean(1), strict=True):
    flag = "  <- moved" if a != b else ""
    print(f"{m.name:<7} draw 1: rank {a + 1:2} ({sa:.3f})"
          f"  draw 2: rank {b + 1:2} ({sb:.3f}){flag}")
