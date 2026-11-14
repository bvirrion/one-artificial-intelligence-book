import numpy as np
from lab.rag import first_hit, fuse
from rewrite import expand, feedback
from setup import load

qs, chunks, bm25, first, test = load()
rewrites = {"as asked": lambda q: q, "neighbours": lambda q: expand(q, bm25),
            "feedback": lambda q: feedback(q, bm25, chunks)}
lists = {name: [[i for i, _ in bm25.search(rewrite(q.question), 100)] for q in qs]
         for name, rewrite in rewrites.items()}
searches = {"as asked": 1, "neighbours": 1, "feedback": 2}
for names in (["as asked"], ["as asked", "feedback"], ["as asked", "neighbours", "feedback"]):
    fused = [fuse([lists[n][j] for n in names]) for j in range(len(qs))]
    ranks = np.array([first_hit([chunks[i] for i in f[:50]], q)
                      for f, q in zip(fused, qs, strict=True)])
    rr = np.where(ranks > 0, 1 / np.maximum(ranks, 1), 0)
    at5, cost = np.mean((ranks > 0) & (ranks <= 5)), sum(searches[n] for n in names)
    print(f"{' + '.join(names):34} searches {cost}  MRR {rr.mean():.3f}  at 5 {at5:.3f}"
          f"  at 50 {np.mean(ranks > 0):.3f}")
