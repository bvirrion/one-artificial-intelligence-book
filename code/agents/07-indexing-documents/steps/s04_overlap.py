from lab.rag import BM25Index, chunk
from questions import questions, touched, whole

docs, items = questions()
stored = sum(len(text) for _, _, text in docs)
print(f"{'overlap':>8}{'chunks':>8}{'whole':>8}{'part':>8}{'stored / corpus':>17}")
for overlap in (0, 40, 100, 200, 300):
    chunks = [c for _, doc_id, text in docs for c in chunk(doc_id, text, 400, overlap)]
    index = BM25Index().build([c.text for c in chunks])
    found = [[chunks[i] for i, _ in index.search(item.question, 5)] for item in items]
    ok = sum(whole(f, item) for f, item in zip(found, items, strict=True)) / len(items)
    part = sum(touched(f, item) for f, item in zip(found, items, strict=True)) / len(items)
    size = sum(len(c.text) for c in chunks) / stored
    print(f"{overlap:8d}{len(chunks):8d}{ok:8.3f}{part:8.3f}{size:17.2f}")
