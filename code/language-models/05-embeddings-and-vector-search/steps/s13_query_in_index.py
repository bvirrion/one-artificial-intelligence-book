from lab.retrieval import ExactIndex, IVFIndex, embed_paragraphs, first_sentence_task, load_vectors, recall_at_k

vectors = load_vectors()
queries, answers, _ = first_sentence_task()
x = embed_paragraphs(answers, vectors, a=1e-4)
fresh = embed_paragraphs(queries[::7], vectors, a=1e-4)
inside = x[::7]
index = ExactIndex().build(x)
ivf = IVFIndex(int(len(x) ** 0.5)).build(x)
print("nprobe  recall at 1, queries from the index  recall at 1, real queries")
for nprobe in (1, 2, 8):
    ivf.nprobe = nprobe
    a = recall_at_k(ivf.search(inside, 1), index.search(inside, 1))
    b = recall_at_k(ivf.search(fresh, 1), index.search(fresh, 1))
    print(f"{nprobe:6d} {a:36.3f} {b:26.3f}")
