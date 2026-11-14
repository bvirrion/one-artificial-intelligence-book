"""What a reranker reads about a question and one of its candidates: the first stage's score
and rank, and what the two share, word by word and pair by pair."""
import math
from functools import cache

import numpy as np
from lab.rag import words

NAMES = ("bm25", "log rank", "shared", "shared idf", "bigrams", "log length")


@cache
def chunk_words(text):
    w = words(text)
    return set(w), set(zip(w, w[1:], strict=False))


def pair_features(question, ids, chunks, bm25):
    """One row per candidate, in the first stage's order."""
    q = words(question)
    idf = {w: bm25.idf(w) for w in set(q)}
    total, pairs = sum(idf.values()) or 1.0, set(zip(q, q[1:], strict=False))
    s = bm25.scores(question)
    rows = []
    for rank, i in enumerate(ids, start=1):
        seen, seen_pairs = chunk_words(chunks[i].text)
        shared = idf.keys() & seen
        rows.append([s[i], math.log(rank), len(shared) / len(idf),
                     sum(idf[w] for w in shared) / total, len(pairs & seen_pairs),
                     math.log(len(chunks[i].text))])
    return np.array(rows)
