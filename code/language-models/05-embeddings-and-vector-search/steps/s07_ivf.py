import numpy as np
from lab.retrieval import ExactIndex, embed_paragraphs, first_sentence_task, load_vectors, normalise, recall_at_k

vectors = load_vectors()
queries, answers, _ = first_sentence_task()
x = embed_paragraphs(answers, vectors, a=1e-4)
q = embed_paragraphs(queries[::7], vectors, a=1e-4)
truth = ExactIndex().build(x).search(q, 10)
nlist = int(len(x) ** 0.5)
rng = np.random.default_rng(0)
centres = x[rng.choice(len(x), nlist, replace=False)].copy()
for _ in range(10):
    cell = np.argmax(x @ centres.T, axis=1)
    for c in range(nlist):
        if (cell == c).any():
            centres[c] = x[cell == c].mean(axis=0)
    centres = normalise(centres)
cell = np.argmax(x @ centres.T, axis=1)
lists = [np.flatnonzero(cell == c) for c in range(nlist)]
sizes = sorted(map(len, lists))
print(f"{nlist} lists, sizes from {sizes[0]} to {sizes[-1]}, median {sizes[nlist // 2]}")

print("nprobe  vectors read per query  neighbour recall at 10")
order = np.argsort(-(q @ centres.T), axis=1)
for nprobe in (1, 2, 4, 8, 16, 32):
    read, found = 0, np.full((len(q), 10), -1)
    for r, v in enumerate(q):
        ids = np.concatenate([lists[c] for c in order[r, :nprobe]])
        read += len(ids) + nlist
        best = ids[np.argsort(-(x[ids] @ v))[:10]]
        found[r, : len(best)] = best
    print(f"{nprobe:6d} {read / len(q):23.0f} {recall_at_k(found, truth):23.3f}")
