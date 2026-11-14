"""Exercise 6: pseudo-relevance feedback's two knobs, chosen on half the questions and scored on
the other half, fused with the query as asked."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.rag import first_hit, fuse  # noqa: E402
from rewrite import feedback  # noqa: E402
from setup import load  # noqa: E402

qs, chunks, bm25, first, test = load()
asked = [[i for i, _ in bm25.search(q.question, 100)] for q in qs]


def mrr(k, n, half):
    js = range(half, len(qs), 2)
    rr = []
    for j in js:
        fb = [i for i, _ in bm25.search(feedback(qs[j].question, bm25, chunks, k, n), 100)]
        r = first_hit([chunks[i] for i in fuse([asked[j], fb])[:50]], qs[j])
        rr.append(1 / r if r else 0.0)
    return float(np.mean(rr))


base = [float(np.mean([1 / r if r else 0.0 for r in
                       (first_hit([chunks[i] for i in asked[j][:50]], qs[j])
                        for j in range(h, len(qs), 2))])) for h in (0, 1)]
print(f"as asked: tune {base[0]:.3f}  test {base[1]:.3f}")
grid = {(k, n): (mrr(k, n, 0), mrr(k, n, 1)) for k in (1, 3, 10) for n in (3, 10)}
for (k, n), (tune, test_) in grid.items():
    print(f"k {k:2d} n {n:2d}: tune {tune:.3f}  test {test_:.3f}")
best = max(grid, key=lambda kn: grid[kn][0])
print(f"chosen on tune: k {best[0]}, n {best[1]}; test {grid[best][1]:.3f} against {base[1]:.3f}")
