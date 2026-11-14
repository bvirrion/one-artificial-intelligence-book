import numpy as np
from bench import benchmark
from lab.harness import Item, run
from population import matrix, population

suite, models = benchmark(seed=1), population()
items = list(suite.items)
wrong = [i for i, it in enumerate(items) if it.meta["kind"] == "compare"][:10]
for i in wrong:  # a slip in the answer key: "Larger" keyed with the smaller number
    a, b = (int(w) for w in items[i].prompt.rstrip("?").split() if w.isdigit())
    items[i] = Item(items[i].id, items[i].prompt, str(min(a, b)), items[i].meta)
keyed = suite.replace(items=tuple(items), name="bench-1-miskeyed")
X = matrix(keyed, models)


def discrimination(X):
    """Each item's correlation with the rest of the benchmark; nan if all or none pass."""
    d = np.full(X.shape[1], np.nan)
    for i in range(X.shape[1]):
        if 0 < X[:, i].mean() < 1:
            d[i] = np.corrcoef(X[:, i], X.sum(axis=1) - X[:, i])[0, 1]
    return d


d = discrimination(X)
flagged = set(np.flatnonzero(d < 0))
print(f"items with negative discrimination: {len(flagged)}")
print(f"of the 10 miskeyed items: {len(flagged & set(wrong))} negative, "
      f"{sum(np.isnan(d[i]) for i in wrong)} passed by no model")
best = np.argsort(-X.mean(axis=1))[:4]  # the four best models on the benchmark
replies = [[r["reply"].strip() for r in run(keyed, models[j]).records] for j in best]
agree = [i for i in np.flatnonzero(X.mean(axis=0) == 0)  # they agree, not with the key
         if len({rs[i] for rs in replies}) == 1 and replies[0][i] != items[i].target]
print(f"items no model passes on which the four best models give one same reply: {len(agree)}"
      f", {len(set(agree) & set(wrong))} of them miskeyed")
