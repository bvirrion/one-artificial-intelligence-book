import math
import random
from collections import Counter

from lab.data import DATA

text = (DATA / "one_course_sample.txt").read_text(encoding="utf8")
alphabet = sorted(set(text))
cut = int(0.9 * len(text))
train, val = text[:cut], text[cut:]
print(f"train {len(train)}, val {len(val)}, alphabet {len(alphabet)}")

def fit(text, n):
    """Counts of the next character after each context of n - 1 characters."""
    table: dict[str, Counter] = {}
    for i in range(n - 1, len(text)):
        table.setdefault(text[i - n + 1 : i], Counter())[text[i]] += 1
    return table, {context: sum(c.values()) for context, c in table.items()}


def perplexity(sample, n, fitted, k):
    table, totals = fitted
    empty, v, loss, zeros, m = Counter(), len(alphabet), 0.0, 0, len(sample) - n + 1
    for i in range(n - 1, len(sample)):
        context = sample[i - n + 1 : i]
        seen = table.get(context, empty)[sample[i]]
        if seen + k == 0:
            zeros += 1
            continue
        loss -= math.log((seen + k) / (totals.get(context, 0) + k * v))
    return (math.inf if zeros else math.exp(loss / m)), zeros / m


def generate(n, fitted, length, rng):
    table, out = fitted[0], train[1000 : 1000 + n - 1]
    for _ in range(length):
        following = table[out[len(out) - n + 1 :]]
        out += rng.choices(list(following), weights=following.values())[0]
    return out


def copied(sample, width=30):
    """The share of the sample's windows of this width that occur word for word in train."""
    windows = [sample[i : i + width] for i in range(len(sample) - width)]
    seen = {train[i : i + width] for i in range(len(train) - width)}
    return sum(w in seen for w in windows) / len(windows)


rng = random.Random(1)
for n in (3, 5, 6, 8, 10, 12, 16, 20):
    sample = generate(n, fit(train, n), 3000, rng)
    print(f"n={n:2d} copied {copied(sample):.3f}  {sample[100:160]!r}")
