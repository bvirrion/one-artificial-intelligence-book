import time

import numpy as np
from lab.retrieval import ExactIndex, embed_paragraphs, first_sentence_task, load_vectors, normalise

vectors = load_vectors()
queries, answers, _ = first_sentence_task()
x = embed_paragraphs(answers, vectors)
q = embed_paragraphs(queries[:200], vectors)
rng = np.random.default_rng(0)
print("         N  ms per query  bytes of vectors")
for n in (1_000, 4_000, len(x), 50_000, 200_000, 800_000):
    data = x[:n] if n <= len(x) else normalise(rng.standard_normal((n, x.shape[1]), dtype=np.float32))
    index = ExactIndex().build(data)
    start = time.perf_counter()
    for v in q:
        index.search(v, 10)
    print(f"{n:10d} {1000 * (time.perf_counter() - start) / len(q):13.3f} {data.nbytes:17d}")
