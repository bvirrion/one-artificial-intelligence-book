"""Exercise 2: one chunk a town, its four facts in one passage, against one chunk a fact;
the passage found, the answer right and the tokens a question, for k = 1 and 2."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from catalogue import CATALOGUE, index  # noqa: E402
from lab.rag import Chunk, Store  # noqa: E402
from lab.reader import answer_many, encode, load, prompt  # noqa: E402

model, _ = load()
towns = Store()
for at in range(0, len(CATALOGUE), 4):
    text = " ".join(f.passage() for f in CATALOGUE[at:at + 4])
    towns.add([Chunk(CATALOGUE[at].town, 0, len(text), text, {})])
for label, store in (("a fact a chunk", index(CATALOGUE)), ("a town a chunk", towns)):
    for k in (1, 2):
        items = [(f.question(), [c.text for c in store.search(f.question(), k,
                                                                mode="lexical")])
                 for f in CATALOGUE]
        found = sum(any(f.passage() in t for t in texts)
                    for f, (_, texts) in zip(CATALOGUE, items, strict=True)) / 400
        replies = answer_many(model, items)
        right = sum(r.text == f.value for r, f in zip(replies, CATALOGUE, strict=True)) / 400
        tokens = sum(len(encode(prompt(q, t))) for q, t in items) / 400
        print(f"{label}, k={k}: found {found:.3f}, right {right:.3f}, {tokens:5.1f} tokens")
