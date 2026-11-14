"""Exercise 3: how deep CROSS should reread. CROSS scores each chunk on its own, so the scores
of the top 20 give the reranking at depth 5 and 10 too."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from cross import load as load_cross  # noqa: E402
from lab.rag import first_hit, fuse  # noqa: E402
from setup import load  # noqa: E402

qs, chunks, bm25, first, test = load()
score, _ = load_cross()
unseen = [j for j, t in enumerate(test) if t]
scores = {j: score(qs[j].question, [chunks[i].text for i in first[j][:20]]) for j in unseen}
for depth in (5, 10, 20):
    rr = {"BM25": [], "CROSS": [], "fused": []}
    for j in unseen:
        ids, s = first[j][:depth], np.array(scores[j][:depth])
        cross = [ids[k] for k in np.argsort(-s, kind="stable")]
        for name, order in (("BM25", ids), ("CROSS", cross), ("fused", fuse([ids, cross]))):
            r = first_hit([chunks[i] for i in order], qs[j])
            rr[name].append(1 / r if r else 0.0)
    print(f"depth {depth:2}: MRR " + ", ".join(f"{n} {np.mean(v):.3f}" for n, v in rr.items()))
