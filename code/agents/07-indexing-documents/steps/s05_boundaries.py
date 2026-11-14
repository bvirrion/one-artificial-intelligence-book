from lab.rag import BM25Index, chunk
from questions import questions, touched, whole

docs, items = questions()
print(f"{'cut':>10}{'size':>6}{'chunks':>8}{'mean':>6}{'whole':>8}{'part':>8}{'split':>7}")
for size in (400, 800, 1600):
    for boundary in (None, "paragraph"):
        chunks = [c for _, d, text in docs for c in chunk(d, text, size, boundary=boundary)]
        index = BM25Index().build([c.text for c in chunks])
        found = [[chunks[i] for i, _ in index.search(item.question, 5)] for item in items]
        ok = sum(whole(f, it) for f, it in zip(found, items, strict=True)) / len(items)
        part = sum(touched(f, it) for f, it in zip(found, items, strict=True)) / len(items)
        split = sum(not whole(chunks, it) for it in items)  # no chunk at all holds it whole
        mean = sum(len(c.text) for c in chunks) / len(chunks)
        print(f"{boundary or 'anywhere':>10}{size:6d}{len(chunks):8d}{mean:6.0f}{ok:8.3f}"
              f"{part:8.3f}{split:7d}")
