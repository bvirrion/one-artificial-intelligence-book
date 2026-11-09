"""The weekend problem's last part: test the rule on the 8 MB base corpus, scored on its held-out documents."""
import math
from collections import Counter

from lab.corpus import load_documents

train = "".join(text for _, _, text in load_documents("base", split="train"))
val = "".join(text for _, _, text in load_documents("base", split="val"))
v = len(set(train) | set(val))
print(f"train {len(train)} characters, val {len(val)}, alphabet {v}")
K = 0.1
for n in (3, 4, 5, 6, 7, 8):
    grams, contexts = Counter(), Counter()
    for i in range(n - 1, len(train)):
        grams[train[i - n + 1 : i + 1]] += 1
        contexts[train[i - n + 1 : i]] += 1
    loss, m = 0.0, len(val) - n + 1
    for i in range(n - 1, len(val)):
        loss -= math.log((grams[val[i - n + 1 : i + 1]] + K) / (contexts[val[i - n + 1 : i]] + K * v))
    print(f"n={n} contexts {len(contexts):8d} val perplexity {math.exp(loss / m):.3f}", flush=True)
