"""Exercise 2: the idf of a word found in every chunk, BM25's and the form without the 1."""
import math

for n_total, n in ((14_076, 14_076), (14_076, 7_038), (14_076, 13_000), (14_076, 1)):
    bm25 = math.log(1 + (n_total - n + 0.5) / (n + 0.5))
    classic = math.log((n_total - n + 0.5) / (n + 0.5))
    print(f"N {n_total}, in {n:6d} chunks: BM25 idf {bm25:9.6f}, "
          f"without the 1 {classic:9.4f}")
