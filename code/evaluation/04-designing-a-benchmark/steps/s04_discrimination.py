import numpy as np
from bench import benchmark
from lab.harness import run
from population import matrix, population

suite, models = benchmark(seed=1), population()
X = matrix(suite, models)


def discrimination(X):
    """Each item's correlation with the rest of the benchmark; nan if all or none pass."""
    d = np.full(X.shape[1], np.nan)
    for i in range(X.shape[1]):
        if 0 < X[:, i].mean() < 1:
            d[i] = np.corrcoef(X[:, i], X.sum(axis=1) - X[:, i])[0, 1]
    return d


d = discrimination(X)
says = [r["reply"] for r in run(suite, models[0]).records]  # what B, the best, replies
print(f"{np.sum(~np.isnan(d))} items rank models; mean discrimination {np.nanmean(d):.2f}")
print(f"negative for {np.sum(d < 0)} items, the most negative:")
for i in np.argsort(np.nan_to_num(d, nan=9.0))[:4]:
    who = " ".join(m.name for m, x in zip(models, X[:, i], strict=True) if x)
    it = suite.items[i]
    print(f"  {d[i]:+.2f}  {it.prompt!r} -> {it.target}  B says {says[i]}  passed by {who}")
