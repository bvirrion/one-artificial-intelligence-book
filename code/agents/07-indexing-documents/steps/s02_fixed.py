from lab.rag import BM25Index, chunk
from questions import questions, touched, whole

docs, items = questions()
chunks = [c for _, doc_id, text in docs for c in chunk(doc_id, text, size=400)]
print(f"{len(chunks)} chunks of at most 400 characters")
index = BM25Index().build([c.text for c in chunks])  # the lexical index of section 7.4
found = [[chunks[i] for i, _ in index.search(item.question, 5)] for item in items]
for name, test in (("holds the answer whole", whole), ("holds part of it", touched)):
    share = sum(test(f, item) for f, item in zip(found, items, strict=True)) / len(items)
    print(f"recall at 5, a chunk {name}: {share:.3f}")
cut = next(k for k, (f, item) in enumerate(zip(found, items, strict=True))
           if "lens" in item.doc_id and touched(f[:1], item) and not whole(f, item))
item, best = items[cut], found[cut][0]
print(f"question {cut}: {item.question[:80]}")
print(f"best chunk ends: ...{best.text[-68:]!r}")
print(f"the answer:      {item.answer[:76]}")
