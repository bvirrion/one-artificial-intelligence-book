"""Every quantity BM25 needs for one query and one document, to check the score by hand."""
import numpy as np
import skit as K

query = "wireless headphones"
d = min(set(K.postings["headphones"]) & set(K.postings["wireless"]))  # has both terms
print(f"document {d}: {K.docs[d]!r}")
print(f"N = {K.N}, document length {K.length[d]:.0f}, mean length {K.length.mean():.2f}")
for t in K.terms(query):
    tf = K.postings[t].get(d, 0)
    print(f"{t:11s} df {K.df[t]:4d}  tf {tf}  "
          f"idf {np.log(1 + (K.N - K.df[t] + 0.5) / (K.df[t] + 0.5)):.4f}")
print(f"BM25 with k1 = 1.2, b = 0.75: {K.bm25(query)[d]:.4f}")
