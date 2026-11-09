"""Exercise 4: search only one subject. Filter after the index, or inside it?"""

import numpy as np
from lab.retrieval import ExactIndex, IVFIndex, embed_paragraphs, first_sentence_task, load_vectors, recall_at_k

vectors = load_vectors()
queries, answers, domains = first_sentence_task()
x = embed_paragraphs(answers, vectors, a=1e-4)
q = embed_paragraphs(queries[::7], vectors, a=1e-4)
keep = np.array([d == "physics" for d in domains])
print(f"physics is {keep.mean():.3f} of the paragraphs")
inside = np.flatnonzero(keep)
truth = inside[ExactIndex().build(x[inside]).search(q, 10)]
ivf = IVFIndex(int(len(x) ** 0.5), nprobe=8).build(x)

found = ivf.search(q, 10)
kept = sum(int(keep[row[row >= 0]].sum()) for row in found)
after = recall_at_k(np.where(keep[found], found, -1), truth)
print(f"after the search, top 10 kept: {kept / len(q):.2f} results per query, recall {after:.3f}")

over = ivf.search(q, 100)
out = np.full((len(q), 10), -1)
for r, row in enumerate(over):
    good = row[(row >= 0) & keep[row]][:10]
    out[r, : len(good)] = good
print(f"over-fetch 100, then filter: recall {recall_at_k(out, truth):.3f}")

order = np.argsort(-(q @ ivf.centres.T), axis=1)
out = np.full((len(q), 10), -1)
for r, v in enumerate(q):
    ids = np.concatenate([ivf.lists[c] for c in order[r, :8]])
    ids = ids[keep[ids]]
    best = ids[np.argsort(-(x[ids] @ v))[:10]]
    out[r, : len(best)] = best
print(f"filter inside the lists, nprobe 8: recall {recall_at_k(out, truth):.3f}")
