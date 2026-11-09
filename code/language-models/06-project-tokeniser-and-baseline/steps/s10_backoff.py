import math
from collections import Counter, defaultdict

from lab.baseline import backoff_val_loss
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
EMPTY = Counter()


def p(context, t, a):
    if not context:
        row = tables[0][()]
        return (row[t] + a / 512) / (row.total() + a)
    row = tables[len(context)].get(tuple(context), EMPTY)
    return (row[t] + a * p(context[1:], t, a)) / (row.total() + a)


for a in (3.0, 30.0, 300.0):
    loss = -sum(math.log(p(val[i - ORDER : i], val[i], a)) for i in range(ORDER, 3000)) / (3000 - ORDER)
    print(f"strength {a:5.0f}, first 3000 validation tokens: {loss:.3f}")
print("the lab's, n = 4, all of validation:", f"{backoff_val_loss(tokens, 4, 512, 30.0):.3f}")
