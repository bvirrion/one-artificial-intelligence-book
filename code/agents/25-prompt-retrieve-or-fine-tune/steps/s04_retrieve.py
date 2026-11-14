import numpy as np
from catalogue import CATALOGUE, index, reworded
from lab.reader import answer_many, encode, load, prompt

model, _ = load()
store = index(CATALOGUE)
for k in (1, 2, 4, 8):
    for label, ask in (("as asked", lambda f: f.question()), ("reworded", reworded)):
        items = [(ask(f), [c.text for c in store.search(ask(f), k, mode="lexical")])
                 for f in CATALOGUE]
        found = np.mean([f.passage() in t
                         for f, (_, t) in zip(CATALOGUE, items, strict=True)])
        replies = answer_many(model, items)
        right = np.mean([r.text == f.value for r, f in zip(replies, CATALOGUE, strict=True)])
        tokens = np.mean([len(encode(prompt(q, t))) for q, t in items])
        print(f"k={k}, {label}: passage found {found:.3f}, {right:.3f} right,"
              f" {tokens:5.1f} tokens a question")
