"""Search relevance on the generated shop (chapter 18)."""
import re
from collections import Counter

import numpy as np
from searchshop import catalogue, judgements, queries

items = catalogue()  # lab.recsim's 2,000 items, each with a generated title and text
docs = [it.text for it in items]
test = queries(items, 1_000, seed=1)  # 250 queries of each kind
grade = judgements(items, test)  # 3: matches the query, 2: same type, 1: same category
kind = np.array([q.kind for q in test])


def terms(text):
    """Lower-case runs of letters and digits."""
    return re.findall(r"[a-z0-9]+", text.lower())


postings = {}  # term -> {document: how often the term occurs in it}
length = np.zeros(len(docs))
for d, text in enumerate(docs):
    words = terms(text)
    length[d] = len(words)
    for t, tf in Counter(words).items():
        postings.setdefault(t, {})[d] = tf
df = {t: len(p) for t, p in postings.items()}  # document frequency

print(f"{len(postings):,} terms, {sum(df.values()):,} postings, "
      f"{length.mean():.1f} terms per document")
for t in ("headphones", "wireless", "range", "zarnik"):
    print(f"{t:10s} df {df[t]:5,d}  first postings: {list(postings[t].items())[:4]}")
