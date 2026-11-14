"""Weekend problem: the live-item budget and the saturation date."""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from bench import benchmark  # noqa: E402
from population import matrix, population, versions  # noqa: E402

models = population()
X, Y = matrix(benchmark(seed=1), models), matrix(benchmark(seed=2), models)
px, py = X.mean(0), Y.mean(0)
lx, ly = np.flatnonzero((px > 0) & (px < 1)), np.flatnonzero((py > 0) & (py < 1))
print(f"live items: {len(lx)} in draw 1, {len(ly)} in draw 2")
full = spearmanr(X.mean(1), Y.mean(1))[0]
print(f"full benchmarks, 400 items: rank correlation {full:.3f}")
rng = np.random.default_rng(0)
for k in (50, 100, 150):
    r_any = [spearmanr(X[:, rng.choice(400, k, replace=False)].mean(1),
                       Y[:, rng.choice(400, k, replace=False)].mean(1))[0] for _ in range(500)]
    r_live = [spearmanr(X[:, rng.choice(lx, k, replace=False)].mean(1),
                        Y[:, rng.choice(ly, k, replace=False)].mean(1))[0] for _ in range(500)]
    print(f"{k:3} items: any {np.mean(r_any):.3f}  live only {np.mean(r_live):.3f}")
chain = versions()
E = matrix(benchmark(seed=4, hard=0.0, name="easy"), chain)
for i in range(1, len(chain)):
    d = E[i] - E[i - 1]
    mde = (1.960 + 0.842) * d.std(ddof=1) / np.sqrt(len(d))
    print(f"{chain[i - 1].name} -> {chain[i].name}: gain {d.mean():+.3f}  detectable {mde:.3f}")
