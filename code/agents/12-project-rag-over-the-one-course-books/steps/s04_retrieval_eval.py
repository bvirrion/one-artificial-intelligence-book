from statistics import median

from lab.harness import Scripted, run
from lab.rag import words
from project import CHUNKS, RETRIEVAL, retrieve

bm25 = Scripted(retrieve, "BM25 top 5")
results = run(RETRIEVAL, bm25, cache=False)  # the index is not in retrieve's source: no cache
mrr = results.score(by="domain")
recall = results.score(by="domain", metric="passed")
print(f"{'':10} {'n':>4} {'MRR at 5':>22} {'recall at 5':>22}")
for d in sorted(mrr, key=lambda d: (d == "all", d)):
    print(f"{d:10} {recall[d].n:4} {mrr[d].fmt():>22} {recall[d].fmt():>22}")
print(f"suite {RETRIEVAL.fingerprint()}, model {bm25.id}\n")
texts = [f" {' '.join(words(c.text))} " for c in CHUNKS]
named, per = {}, {}  # how many chunks name the term; did the source come back?
for r in results.records:
    term = f" {' '.join(words(r['request'])[3:])} "  # after "what is a"
    n = sum(term in t for t in texts)
    band = "1-4" if n < 5 else "5-19" if n < 20 else "20-99" if n < 100 else "100+"
    named.setdefault(band, []).append(r["passed"])
    per.setdefault(r["meta"]["domain"], []).append(n)
for band in ("1-4", "5-19", "20-99", "100+"):
    hits = named[band]
    print(f"term in {band:>5} chunks: {len(hits):3} questions, "
          f"recall at 5 {sum(hits) / len(hits):.3f}")
print("median chunks naming the term: "
      + ", ".join(f"{d} {median(v):g}" for d, v in sorted(per.items())))
