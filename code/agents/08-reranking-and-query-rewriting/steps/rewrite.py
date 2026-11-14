"""Two rewrites of a query that need no model: each rarer word joined by its two nearest
neighbours in Book 5's word vectors, and the query joined by the five words that best mark the
first stage's top three chunks (pseudo-relevance feedback)."""
from collections import Counter

import numpy as np
from lab.rag import words
from lab.retrieval import load_vectors

VECTORS = load_vectors()
VOCAB = {w: i for i, w in enumerate(VECTORS["vocab"])}
WORD = VECTORS["word"].numpy()
UNIT = WORD / np.linalg.norm(WORD, axis=1, keepdims=True)


def neighbours(word, n=2, floor=0.5):
    if word not in VOCAB:
        return []
    sim = UNIT @ UNIT[VOCAB[word]]
    sim[VOCAB[word]] = -1
    return [VECTORS["vocab"][i] for i in np.argsort(-sim)[:n] if sim[i] > floor]


def expand(query, bm25):
    extra = [n for w in dict.fromkeys(words(query)) if bm25.idf(w) > 2 for n in neighbours(w)]
    return " ".join([query] + extra)


def feedback(query, bm25, chunks, k=3, n=5):
    top = Counter(w for i, _ in bm25.search(query, k) for w in words(chunks[i].text))
    asked = set(words(query))
    best = sorted((w for w in top if w not in asked and bm25.idf(w) > 2),
                  key=lambda w: (-top[w] * bm25.idf(w), w))[:n]
    return " ".join([query] + best)
