import json
import random
import textwrap
from collections import Counter

from docs import NEW_FAMILIES, TRAIN_FAMILIES, label, render, splits

record = label(random.Random(7))
print(textwrap.fill(json.dumps(record), 90))
for family in TRAIN_FAMILIES + NEW_FAMILIES:  # one record, as each family writes it
    print(f"--- {family}" + (" (new)" if family in NEW_FAMILIES else ""))
    print(render(record, family, random.Random(f"{family}:7")))

train, dev, test = splits()
for name, docs in (("train", train), ("dev", dev), ("test", test)):
    families = Counter(family for _, _, family in docs)
    counts = ", ".join(f"{f} {n}" for f, n in families.items())
    print(f"{name:5} {len(docs):5d} documents: {counts}")
longest = max(test, key=lambda d: len(d[0]))
print(f"longest test document: {len(longest[0])} characters ({longest[2]})")
