"""The weekend problem: vectors each index reads per query at 95% neighbour recall, at two sizes."""

import numpy as np
from lab.retrieval import (
    ExactIndex,
    HNSWIndex,
    IVFIndex,
    embed_paragraphs,
    first_sentence_task,
    load_vectors,
    recall_at_k,
)


class Counted(np.ndarray):
    """An array that counts the rows read through a list of indices."""

    read = 0

    def __getitem__(self, key):
        if isinstance(key, list):
            Counted.read += len(key)
        return super().__getitem__(key)


vectors = load_vectors()
queries, answers, _ = first_sentence_task()
full = embed_paragraphs(answers, vectors, a=1e-4)
q = embed_paragraphs(queries[::29], vectors, a=1e-4)
for n in (3660, 14643):
    x = full[:n]
    truth = ExactIndex().build(x).search(q, 10)
    nlist = int(n**0.5)
    ivf = IVFIndex(nlist).build(x)
    for nprobe in range(1, nlist):
        ivf.nprobe = nprobe
        if recall_at_k(ivf.search(q, 10), truth) >= 0.95:
            read = sum(
                sum(len(ivf.lists[c]) for c in row) for row in np.argsort(-(q @ ivf.centres.T), axis=1)[:, :nprobe]
            )
            print(f"N {n}: ivf nprobe {nprobe} of {nlist}, reads {read / len(q) + nlist:.0f} vectors per query")
            break
    hnsw = HNSWIndex(M=16, ef_construction=64).build(x)
    hnsw.x = x.view(Counted)
    for ef in (10, 15, 20, 25, 30, 40, 60, 80):
        hnsw.ef_search = ef
        Counted.read = 0
        if recall_at_k(hnsw.search(q, 10), truth) >= 0.95:
            links = sum(len(v) for layer in hnsw.links for v in layer.values())
            print(
                f"N {n}: hnsw ef {ef}, reads {Counted.read / len(q):.0f} vectors per query, "
                f"{links / n:.1f} links per vector"
            )
            break
