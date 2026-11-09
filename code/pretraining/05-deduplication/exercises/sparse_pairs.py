"""Exercise 4: every pair's intersection from one sparse matrix product, and MinHash's recall against that truth."""
import itertools
import json
import time

import numpy as np
from lab.dedup import near_duplicates, shingles
from lab.runcache import cache_dir
from scipy import sparse

pages = [json.loads(line) for line in open(cache_dir() / "pretraining-05" / "pages.jsonl", encoding="utf8")]
texts = [p["text"] for p in pages if p["text"]]
start = time.perf_counter()
sets = [shingles(t) for t in texts]
column = {g: i for i, g in enumerate(np.unique(np.concatenate(sets)))}
rows = np.repeat(np.arange(len(sets)), [len(s) for s in sets])
cols = np.array([column[g] for s in sets for g in s])
x = sparse.csr_matrix((np.ones(len(cols), dtype=np.float32), (rows, cols)), shape=(len(sets), len(column)))
inter = sparse.triu(x @ x.T, k=1).tocoo()
size = np.array([len(s) for s in sets])
j = inter.data / (size[inter.row] + size[inter.col] - inter.data)
exact = {(int(a), int(b)) for a, b, v in zip(inter.row, inter.col, j, strict=True) if v >= 0.8}
print(f"{len(sets)} pages, {x.nnz:,} shingles stored; {inter.nnz:,} pairs share at least one shingle;"
      f" {len(exact)} pairs have Jaccard >= 0.8; {time.perf_counter() - start:.1f} s")
for bands, rows_ in ((32, 4), (16, 8), (8, 16)):
    clusters = near_duplicates(texts, threshold=0.8, K=bands * rows_, bands=bands, rows=rows_)
    found = {pair for c in clusters for pair in itertools.combinations(c, 2)}
    direct = len(exact & found)
    print(f"MinHash {bands} bands of {rows_}: {direct} of the {len(exact)} pairs found;"
          f" {len(found - exact)} more pairs joined only through a third page")
