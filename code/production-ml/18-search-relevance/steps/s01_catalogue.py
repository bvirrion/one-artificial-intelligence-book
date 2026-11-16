"""Search relevance on the generated shop (chapter 18)."""
import numpy as np
from searchshop import KINDS, catalogue, judgements, queries

items = catalogue()  # lab.recsim's 2,000 items, each with a generated title and text
docs = [it.text for it in items]
test = queries(items, 1_000, seed=1)  # 250 queries of each kind
grade = judgements(items, test)  # 3: matches the query, 2: same type, 1: same category
kind = np.array([q.kind for q in test])

for it in items[:2]:
    print(it.text)
for k in KINDS:
    r = int(np.argmax(kind == k))  # the first test query of this kind
    print(f"{k:10s} {test[r].text!r:24s} items graded 3: {(grade[r] == 3).sum():3d}, "
          f"2: {(grade[r] == 2).sum():3d}, 1: {(grade[r] == 1).sum():3d}")
print(f"{len(test):,} test queries; items graded 3 per query: "
      + ", ".join(f"{k} {(grade[kind == k] == 3).sum(1).mean():.1f}" for k in KINDS))
