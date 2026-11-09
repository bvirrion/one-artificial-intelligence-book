from collections import Counter, defaultdict

from lab.corpus import load_text
from lab.data import DATA
from lab.tokenizer import Tokenizer

tok = Tokenizer.load(DATA / "merges_512.json")
tokens = tok.encode(load_text("sample"))
cut = int(0.9 * len(tokens))
train, val = tokens[:cut], tokens[cut:]
ORDER = 3
tables = [defaultdict(Counter) for _ in range(ORDER + 1)]
for i, t in enumerate(train):
    for m in range(ORDER + 1):
        if i >= m:
            tables[m][tuple(train[i - m : i])][t] += 1
for m in range(ORDER + 1):
    tables[m] = dict(tables[m])


def p(context, t, a):
    if not context:
        row = tables[0][()]
        return (row[t] + a / 512) / (row.total() + a)
    row = tables[len(context)][tuple(context)]
    return (row[t] + a * p(context[1:], t, a)) / (row.total() + a)


print(f"a context seen in training: {p(train[100:103], train[103], 30.0):.4f}")
print(p(val[10:13], val[13], 30.0))
