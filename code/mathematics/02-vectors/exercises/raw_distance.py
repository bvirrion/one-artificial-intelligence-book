"""Exercise: nearest neighbours by plain distance on the raw counts."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("mth02_word_table_d", Path(__file__).with_name("word_table.py"))
word_table = importlib.util.module_from_spec(spec)
spec.loader.exec_module(word_table)


def raw_nearest(queries, n=5):
    vocab, index, table = word_table.build()
    norms = np.linalg.norm(table, axis=1)
    out = {}
    for q in queries:
        dist = np.linalg.norm(table - table[index[q]], axis=1)
        order = [i for i in np.argsort(dist) if vocab[i] != q][:n]
        out[q] = [(vocab[i], round(float(norms[i]), 1)) for i in order]
    return out, float(np.median(norms)), {q: float(norms[index[q]]) for q in queries}


if __name__ == "__main__":
    result, median, own = raw_nearest(("acid", "cell", "codons"))
    print("median norm:", round(median, 2))
    for q, near in result.items():
        print(q, "own norm", round(own[q], 1), near)
