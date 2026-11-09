import re

import numpy as np
from lab.corpus import load_documents
from lab.retrieval import load_vectors

vectors = load_vectors()
index = {w: i for i, w in enumerate(vectors["vocab"])}
table = vectors["word"].numpy()
print(f"{table.shape[0]} words, {table.shape[1]} dimensions")


def embed(text):
    ids = [index[w] for w in re.findall(r"[a-z]+", text.lower()) if w in index]
    v = table[ids].mean(axis=0)
    return v / np.linalg.norm(v)


paragraphs = [p for _, _, text in load_documents("base") for p in text.split("\n\n") if 200 < len(p) < 2000]
x = np.stack([embed(p) for p in paragraphs])
print(f"{x.shape[0]} paragraphs, a matrix of {x.nbytes / 1e6:.1f} MB")
print(f"norms: {np.linalg.norm(x, axis=1).min():.3f} to {np.linalg.norm(x, axis=1).max():.3f}")

query = embed("how does a cell copy its chromosomes before it divides")
for i in np.argsort(-(x @ query))[:3]:
    print(f"{x[i] @ query:.3f} {paragraphs[i][:76]!r}")
