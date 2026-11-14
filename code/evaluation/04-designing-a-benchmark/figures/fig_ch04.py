"""Write the chart data of ch. 4: every item's difficulty and discrimination, the twelve
models' ranks on two draws, the error of 100-item scores, and the chain of versions on
three benchmarks."""
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "steps"))
from bench import benchmark  # noqa: E402
from population import matrix, population, versions  # noqa: E402

OUT = ROOT / "figdata/evaluation/04-designing-a-benchmark"
OUT.mkdir(parents=True, exist_ok=True)
TRAINED = {"echo", "first_letter", "last_word", "plural", "add", "compare"}

suite, models = benchmark(seed=1), population()
X, Y = matrix(suite, models), matrix(benchmark(seed=2), models)
rows = []
for i, it in enumerate(suite.items):
    p = X[:, i].mean()
    if 0 < p < 1:
        d = np.corrcoef(X[:, i], X.sum(axis=1) - X[:, i])[0, 1]
        rows.append(f"{p:.4f},{d:.4f},{int(it.meta['kind'] in TRAINED)}")
(OUT / "items.csv").write_text("p,d,trained\n" + "\n".join(rows) + "\n", encoding="utf8")

rx = np.argsort(np.argsort(-X.mean(1))) + 1
ry = np.argsort(np.argsort(-Y.mean(1))) + 1
rows = [f"{m.name},{a},{b}" for m, a, b in zip(models, rx, ry, strict=True)]
(OUT / "ranks.csv").write_text("model,draw1,draw2\n" + "\n".join(rows) + "\n", encoding="utf8")

chain = versions()
E = matrix(benchmark(seed=4, hard=0.0, name="easy"), chain).mean(1)
M = matrix(suite, chain).mean(1)
H = matrix(benchmark(seed=8, n=800, hard=0.0, new_words=1.0, name="harder"), chain).mean(1)
rows = [f"{int(m.name[1:])},{e:.4f},{s:.4f},{h:.4f}" for m, e, s, h in zip(chain, E, M, H, strict=True)]
(OUT / "versions.csv").write_text("updates,easy,main,harder\n" + "\n".join(rows) + "\n", encoding="utf8")

err = runpy.run_path(str(HERE / "steps/s09_fewer.py"))["err"]  # s09's errors, recomputed
rows = [f"{i},{np.mean(e):.4f}" for i, e in enumerate(err.values())]
(OUT / "fewer.csv").write_text("i,error\n" + "\n".join(rows) + "\n", encoding="utf8")
