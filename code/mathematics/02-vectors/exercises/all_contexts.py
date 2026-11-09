"""Exercise: the same table with the commonest words kept as contexts."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("mth02_word_table", Path(__file__).with_name("word_table.py"))
word_table = importlib.util.module_from_spec(spec)
spec.loader.exec_module(word_table)


def cosine_neighbours(first_context, queries):
    vocab, index, table = word_table.build(first_context=first_context)
    norms = np.linalg.norm(table, axis=1)
    safe = np.where(norms > 0, norms, np.inf)
    result = {}
    for q in queries:
        scores = table @ table[index[q]] / (safe * norms[index[q]])
        result[q] = word_table.nearest(q, scores, vocab)
    return result, int((norms == 0).sum())


if __name__ == "__main__":
    queries = ("acid", "cell", "the", "two", "and")
    for first in (0, 50):
        result, zero = cosine_neighbours(first, queries)
        print("contexts from rank", first, "zero rows", zero)
        for q, near in result.items():
            print(" ", q, near)
