from lab.rag import first_hit
from rewrite import expand
from setup import load

qs, chunks, bm25, first, test = load()
moved = {"lost": [], "gained": []}
for j, q in enumerate(qs):
    before = first_hit([chunks[first[j][0]]], q) == 1
    after = bm25.search(expand(q.question, bm25), 1)[0]
    if before != (first_hit([chunks[after[0]]], q) == 1):
        moved["lost" if before else "gained"].append((j, after))
print(f"right at rank 1 as asked, wrong after the rewrite: {len(moved['lost'])}; "
      f"the reverse: {len(moved['gained'])}")
j, (i, score) = moved["lost"][0]
q = qs[j]
print(f"question {j}: {q.question[:76]}\n  from {q.doc_id}")
print(f"  as asked, rank 1: {chunks[first[j][0]].doc_id}, score "
      f"{bm25.scores(q.question)[first[j][0]]:.1f}")
print(f"  rewritten, rank 1: {chunks[i].doc_id}, score {score:.1f}")
print(f"  rewrite adds: {expand(q.question, bm25)[len(q.question) + 1:][:70]}")
