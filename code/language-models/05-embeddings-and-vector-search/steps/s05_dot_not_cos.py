import re
from collections import Counter

import numpy as np
from lab.retrieval import ExactIndex, first_sentence_task, load_vectors, normalise, recall_at_k

vectors = load_vectors()
queries, answers, _ = first_sentence_task()
index = {w: i for i, w in enumerate(vectors["vocab"])}
table = vectors["word"].numpy()


def total(text):
    """The sum of the word vectors: the mean, multiplied by the length of the text."""
    ids = [index[w] for w in re.findall(r"[a-z]+", text.lower()) if w in index]
    return table[ids].sum(axis=0) if ids else np.zeros(table.shape[1], dtype=np.float32)


raw = np.stack([total(a) for a in answers])
q = normalise(np.stack([total(s) for s in queries[::7]]))
rows = np.arange(0, len(queries), 7)
for name, x in (("unit length", normalise(raw)), ("raw sums", raw)):
    found = ExactIndex().build(x).search(q, 10)
    top = Counter(found[:, 0].tolist())
    longest = np.argsort(-np.linalg.norm(raw, axis=1))[:100]
    share = np.isin(found, longest).mean()
    print(f"{name:12} recall at 10 {recall_at_k(found, rows):.3f}; {len(top)} different paragraphs ever ranked first; "
          f"results among the 100 longest {share:.3f}")
