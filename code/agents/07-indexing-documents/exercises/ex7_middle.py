"""Exercise 7: the questions of s02 taken from the middle of a paragraph (its second sentence,
answered by its third), so that the answer no longer opens its paragraph."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.corpus import load_documents  # noqa: E402
from lab.rag import BM25Index, chunk  # noqa: E402
from questions import SENTENCE, Item, whole  # noqa: E402

docs, found = load_documents(), []
for k, (_, _, text) in enumerate(docs):
    at = 0
    for para in text.split("\n\n"):
        parts = SENTENCE.split(para)
        if 300 < len(para) < 1500 and len(parts) >= 4 and 40 < len(parts[1]) < 250 \
                and 60 < len(parts[2]) < 300 and para.startswith(parts[0] + " " + parts[1]):
            found.append((k, at + len(parts[0]) + 1, parts[1], parts[2]))
        at += len(para) + 2
picked = sorted(random.Random(0).sample(found, 400), key=lambda f: (f[0], -f[1]))
texts = [t for _, _, t in docs]
for k, at, q, _ in picked:
    texts[k] = texts[k][:at] + texts[k][at + len(q) + 1:]
items = []
for k, at, q, a in picked:
    start = at - sum(len(p[2]) + 1 for p in picked if p[0] == k and p[1] < at)
    assert texts[k][start:start + len(a)] == a
    items.append(Item(q, a, docs[k][1], start, start + len(a)))
print(f"{'cut':>10}{'size':>6}{'whole':>8}{'split':>7}")
for size in (400, 800):
    for boundary in (None, "paragraph"):
        chunks = [c for (_, d, _), t in zip(docs, texts, strict=True)
                  for c in chunk(d, t, size, boundary=boundary)]
        index = BM25Index().build([c.text for c in chunks])
        hits = [[chunks[i] for i, _ in index.search(it.question, 5)] for it in items]
        ok = sum(whole(h, it) for h, it in zip(hits, items, strict=True)) / len(items)
        split = sum(not whole(chunks, it) for it in items)
        print(f"{boundary or 'anywhere':>10}{size:6d}{ok:8.3f}{split:7d}")
