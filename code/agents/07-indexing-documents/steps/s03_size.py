from lab.chat import load_tokenizer
from lab.rag import BM25Index, chunk
from questions import questions, touched, whole

docs, items = questions()
tok = load_tokenizer()  # Book 5's tokeniser, to count what the model would be handed
print(f"{'size':>6}{'chunks':>8}{'whole':>8}{'part':>8}{'tokens handed':>15}")
for size in (100, 200, 400, 800, 1600, 3200):
    chunks = [c for _, doc_id, text in docs for c in chunk(doc_id, text, size=size)]
    index = BM25Index().build([c.text for c in chunks])
    found = [[chunks[i] for i, _ in index.search(item.question, 5)] for item in items]
    ok = sum(whole(f, item) for f, item in zip(found, items, strict=True)) / len(items)
    part = sum(touched(f, item) for f, item in zip(found, items, strict=True)) / len(items)
    tokens = sum(len(tok.encode(c.text)) for f in found for c in f) / len(items)
    print(f"{size:6d}{len(chunks):8d}{ok:8.3f}{part:8.3f}{tokens:15.0f}")
