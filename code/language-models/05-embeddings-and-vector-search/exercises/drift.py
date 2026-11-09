"""Exercise 5: change the embedding model and keep the index."""

import numpy as np
import torch
from lab.retrieval import ExactIndex, embed_paragraphs, first_sentence_task, load_vectors, recall_at_k
from lab.runcache import cache_dir

old = load_vectors()
svd = torch.load(cache_dir() / "lm02-svd.pt", weights_only=False)
new = {"vocab": svd["vocab"], "word": np.asarray(svd["U"]) * np.asarray(svd["S"]), "freq": old["freq"]}
print("new vectors", new["word"].shape)
queries, answers, _ = first_sentence_task()
rows = np.arange(0, len(queries), 7)
small = [queries[i] for i in rows]
x_old = embed_paragraphs(answers, old)
x_new = embed_paragraphs(answers, new)
index = ExactIndex().build(x_old)
same = recall_at_k(index.search(embed_paragraphs(small, old), 10), rows)
print(f"old index, old queries: answer recall at 10 {same:.3f}")
print(f"old index, new queries: {recall_at_k(index.search(embed_paragraphs(small, new), 10), rows):.3f}")
print(f"chance: {10 / len(answers):.4f}")
fresh = recall_at_k(ExactIndex().build(x_new).search(embed_paragraphs(small, new), 10), rows)
print(f"new index, new queries: {fresh:.3f}")
