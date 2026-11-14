"""Weekend problem: sizing the index. Part I, the answers a cut splits, predicted from
geometry against the count; Part II, recall at a fixed token budget against chunk size;
Part III, what the index holds in memory."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.chat import load_tokenizer  # noqa: E402
from lab.rag import BM25Index, chunk  # noqa: E402
from questions import questions, whole  # noqa: E402

docs, items = questions()
text_of = {d: t for _, d, t in docs}


def recall(ranked, k):
    return sum(whole(r[:k], it) for r, it in zip(ranked, items, strict=True)) / len(items)


print("Part I: answers split by fixed chunks of 400, predicted and counted")
for o in (0, 40, 100, 200, 300):
    pred = sum(1 - min(1, max(0, (400 - (it.end - it.start)) / (400 - o))) for it in items)
    split = sum(not whole(chunk(it.doc_id, text_of[it.doc_id], 400, o), it) for it in items)
    print(f"  overlap {o:3d}: predicted {pred:6.1f}, counted {split:4d}")
tok, budgets = load_tokenizer(), (1000, 2000, 4000)
print("Part II: recall at 5 and at the k that fits a budget of tokens (fixed chunks)")
print(f"  {'size':>5}{'tokens':>8}{'at 5':>7}" + "".join(f"{f'k, B={b}':>11}{'':>7}"
                                                         for b in budgets))
memory = []
for size in (100, 200, 400, 800, 1600, 3200):
    chunks = [c for _, d, text in docs for c in chunk(d, text, size)]
    sample = random.Random(0).sample(chunks, 1000)
    per = sum(len(tok.encode(c.text)) for c in sample) / len(sample)
    index = BM25Index().build([c.text for c in chunks])
    ranked = [[chunks[i] for i, _ in index.search(it.question, 100)] for it in items]
    ks = [int(b // per) for b in budgets]  # as many chunks as the budget holds, maybe 0
    print(f"  {size:5d}{per:8.1f}{recall(ranked, 5):7.3f}" + "".join(f"{k:11d}{recall(ranked, k):7.3f}"
                                                         for k in ks))
    postings = sum(len(ids) for ids, _ in index.postings.values())
    text = sum(len(c.text.encode("utf8")) for c in chunks)
    memory.append((size, len(chunks), len(chunks) * 100 * 4, text, postings * 16))
print("Part III: memory, MB (vectors of 100 float32, text in UTF-8, postings at 16 bytes)")
for size, n, vec, text, post in memory:
    print(f"  size {size:5d}: {n:6d} chunks, vectors {vec / 1e6:6.1f}, "
          f"text {text / 1e6:5.1f}, postings {post / 1e6:6.1f}")
print(f"  21 million passages of 768 float32: {21e6 * 768 * 4 / 1e9:.1f} GB")
