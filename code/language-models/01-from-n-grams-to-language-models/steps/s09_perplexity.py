import math
from collections import Counter
from itertools import pairwise

from lab.data import DATA

text = (DATA / "one_course_sample.txt").read_text(encoding="utf8")
alphabet = sorted(set(text))
cut = int(0.9 * len(text))
train, val = text[:cut], text[cut:]
print(f"train {len(train)}, val {len(val)}, alphabet {len(alphabet)}")

table: dict[str, Counter] = {}
for a, b in pairwise(train):
    table.setdefault(a, Counter())[b] += 1
print(f"{sum(map(len, table.values()))} pairs seen in train")

def loss(sample, k):
    total = 0.0
    for a, b in pairwise(sample):
        counts = table.get(a, Counter())
        total -= math.log((counts[b] + k) / (sum(counts.values()) + k * len(alphabet)))
    return total / (len(sample) - 1)


print(f"train loss {loss(train, k=1):.3f}")
print(f"val loss   {loss(val, k=1):.3f}")

for k in (10, 1, 0.1, 0.01, 0.001):
    print(f"k={k:<6} val loss {loss(val, k):.4f}")

best = loss(val, k=0.1)
print(f"loss {best:.3f} nats per character, perplexity {math.exp(best):.2f}")
print(f"uniform over the alphabet: loss {math.log(len(alphabet)):.3f}, perplexity {len(alphabet)}")
