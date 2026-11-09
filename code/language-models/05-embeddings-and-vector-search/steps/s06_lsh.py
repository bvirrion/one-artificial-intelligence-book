import numpy as np
from lab.retrieval import ExactIndex, embed_paragraphs, first_sentence_task, load_vectors, recall_at_k

vectors = load_vectors()
queries, answers, _ = first_sentence_task()
x = embed_paragraphs(answers, vectors, a=1e-4)
q = embed_paragraphs(queries[::7], vectors, a=1e-4)
truth = ExactIndex().build(x).search(q, 10)
rng = np.random.default_rng(0)


def codes(v, planes):
    return ((v @ planes.T) > 0) @ (1 << np.arange(planes.shape[0]))


print("does a bit agree as often as the angle predicts? 500 random planes, 2000 pairs of paragraphs:")
planes = rng.standard_normal((500, x.shape[1]), dtype=np.float32)
a, b = x[:2000], x[2000:4000]
angle = np.arccos(np.clip((a * b).sum(axis=1), -1, 1))
same = ((a @ planes.T > 0) == (b @ planes.T > 0)).mean()
print(f"bits that agree {same:.3f}; predicted 1 - angle / pi {(1 - angle / np.pi).mean():.3f}")

print("bits  tables  vectors read per query  neighbour recall at 10")
for bits, tables in ((8, 1), (12, 1), (8, 4), (12, 4), (12, 16)):
    buckets, read, found = [], 0, np.full((len(q), 10), -1)
    for _ in range(tables):
        planes = rng.standard_normal((bits, x.shape[1]), dtype=np.float32)
        code = codes(x, planes)
        buckets.append((planes, {c: np.flatnonzero(code == c) for c in np.unique(code)}))
    for r, v in enumerate(q):
        ids = [table.get(int(codes(v, planes)), np.array([], dtype=np.int64)) for planes, table in buckets]
        ids = np.unique(np.concatenate(ids))
        read += len(ids)
        best = ids[np.argsort(-(x[ids] @ v))[:10]]
        found[r, : len(best)] = best
    print(f"{bits:4d} {tables:7d} {read / len(q):23.0f} {recall_at_k(found, truth):23.3f}")
