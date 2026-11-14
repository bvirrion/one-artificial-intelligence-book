import numpy as np
from catalogue import CATALOGUE
from lab.reader import answer_many, encode, load, passages, prompt

model, _ = load()
for n in (1, 2, 4, 6, 8):
    items, facts = [], []
    for at in range(0, len(CATALOGUE), n):  # the catalogue cut into prompts of n facts
        given = CATALOGUE[at:at + n]
        items += [(f.question(), passages(given)) for f in given]
        facts += given
    replies = answer_many(model, items)
    right = np.mean([r.text == f.value for r, f in zip(replies, facts, strict=True)])
    tokens = np.mean([len(encode(prompt(q, texts))) for q, texts in items])
    print(f"{n} facts in the prompt: {right:.3f} right, {tokens:5.1f} tokens a question")
