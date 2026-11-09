from collections import Counter, defaultdict

import torch
from lab.corpus import load_text
from lab.data import DATA
from lab.tokenizer import Tokenizer

tok = Tokenizer.load(DATA / "merges_512.json")
train = tok.encode(load_text("sample"))
train = train[: int(0.9 * len(train))]
tables = [defaultdict(Counter) for _ in range(4)]
for i, t in enumerate(train):
    for m in range(4):
        if i >= m:
            tables[m][tuple(train[i - m : i])][t] += 1


def row_of(context, a):
    """Back-off probabilities of all 512 tokens after context, the longest order on top."""
    row = tables[len(context)].get(tuple(context), Counter())
    counts = torch.zeros(512)
    counts[list(row)] = torch.tensor(list(row.values()), dtype=torch.float32)
    below = row_of(context[1:], a) if context else torch.full((512,), 1 / 512)
    return (counts + a * below) / (row.total() + a)


def sample(order, a=30.0, n=60, seed=2):
    g = torch.Generator().manual_seed(seed)
    ids = tok.encode("The ")
    for _ in range(n):
        context = tuple(ids[-order:]) if order > 0 else ()
        p = torch.full((512,), 1 / 512) if order < 0 else row_of(context, a)
        ids.append(int(torch.multinomial(p, 1, generator=g)))
    return tok.decode(ids)


for name, order in (("uniform", -1), ("unigram", 0), ("bigram", 1), ("back-off from 4", 3)):
    print(f"{name:16} {ascii(sample(order))}")
