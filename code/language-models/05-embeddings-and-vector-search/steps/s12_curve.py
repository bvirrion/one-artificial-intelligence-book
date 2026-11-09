import time

from lab.retrieval import (
    ExactIndex,
    HNSWIndex,
    IVFIndex,
    LSHIndex,
    embed_paragraphs,
    first_sentence_task,
    load_vectors,
    recall_at_k,
)

vectors = load_vectors()
queries, answers, _ = first_sentence_task()
x = embed_paragraphs(answers, vectors, a=1e-4)
q = embed_paragraphs(queries[::29], vectors, a=1e-4)
exact = ExactIndex().build(x)
truth = exact.search(q, 10)


def row(name, setting, index):
    start = time.perf_counter()
    found = index.search(q, 10)
    print(f"{name:6} {setting:10} {len(q) / (time.perf_counter() - start):8.0f} {recall_at_k(found, truth):6.3f}")


print("method setting    queries/s recall")
start = time.perf_counter()
for v in q:
    exact.search(v, 10)
print(f"exact  -          {len(q) / (time.perf_counter() - start):8.0f}  1.000")
for bits, tables in ((12, 1), (12, 4), (12, 16), (10, 16)):
    row("lsh", f"{bits}x{tables}", LSHIndex(bits, tables).build(x))
start = time.perf_counter()
ivf = IVFIndex(int(len(x) ** 0.5)).build(x)
ivf_build = time.perf_counter() - start
for nprobe in (1, 2, 4, 8, 16, 32):
    ivf.nprobe = nprobe
    row("ivf", f"nprobe {nprobe}", ivf)
start = time.perf_counter()
hnsw = HNSWIndex(M=16, ef_construction=64).build(x)
print(f"build: hnsw {time.perf_counter() - start:.1f} s, ivf {ivf_build:.1f} s")
for ef in (10, 20, 40, 80, 160):
    hnsw.ef_search = ef
    row("hnsw", f"ef {ef}", hnsw)
