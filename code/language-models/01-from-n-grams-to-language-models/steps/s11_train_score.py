import math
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


print(" n  contexts  train(k=0)  val(k=0)  unseen in val  val(k=0.1)")
rows = {}
for n in (1, 2, 3, 4, 5, 6, 8, 12, 20):
    fitted = fit(train, n)
    on_train = perplexity(train, n, fitted, 0)[0]
    on_val, unseen = perplexity(val, n, fitted, 0)
    rows[n] = (on_train, perplexity(val, n, fitted, 0.1)[0])
    print(f"{n:2d} {len(fitted[0]):9d} {on_train:11.3f} {on_val:9.2f} {unseen:14.3f} {rows[n][1]:11.2f}")

print(f"best on the text it counted: n={min(rows, key=lambda n: rows[n][0])}")
print(f"best on validation:          n={min(rows, key=lambda n: rows[n][1])}")
