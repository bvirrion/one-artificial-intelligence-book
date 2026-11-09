import lzma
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


ORDERS = (1, 2, 3, 4, 5, 6)
tables = {n: fit(train, n) for n in ORDERS}


def relative(n, context, char):
    table, totals = tables[n]
    c = context[len(context) - n + 1 :] if n > 1 else ""
    return table[c][char] / totals[c] if c in totals else 0.0


def blend_perplexity(sample, weights):
    start, loss = max(ORDERS) - 1, 0.0
    uniform, *by_order = weights
    for i in range(start, len(sample)):
        context = sample[i - start : i]
        p = uniform / len(alphabet)
        p += sum(w * relative(n, context, sample[i]) for n, w in zip(ORDERS, by_order, strict=True))
        loss -= math.log(p)
    return math.exp(loss / (len(sample) - start))


half = len(val) // 2
tune, held_out = val[:half], val[half:]
grid = [(0.01, 0.01, 0.03, 0.15, 0.8, 0.0, 0.0), (0.01, 0.01, 0.04, 0.14, 0.4, 0.4, 0.0),
        (0.01, 0.01, 0.04, 0.15, 0.3, 0.49, 0.0), (0.01, 0.01, 0.03, 0.1, 0.3, 0.55, 0.0),
        (0.01, 0.01, 0.02, 0.06, 0.2, 0.7, 0.0), (0.01, 0.01, 0.02, 0.06, 0.2, 0.4, 0.3)]
scores = {w: blend_perplexity(tune, w) for w in grid}
for w, s in scores.items():
    print(f"weights {w}: tuning half {s:.3f}")
best = min(scores, key=scores.get)
print(f"chosen {best}: held-out half {blend_perplexity(held_out, best):.3f}")
for n in (4, 5, 6):
    print(f"order {n} alone, k=0.1: held-out half {perplexity(held_out, n, tables[n], 0.1)[0]:.3f}")

def backoff_p(context, char, strength):
    """Each order's counts, with the order below standing in for `strength` more observations."""
    p = 1 / len(alphabet)
    for n in ORDERS:
        table, totals = tables[n]
        c = context[len(context) - n + 1 :] if n > 1 else ""
        seen = table[c][char] if c in totals else 0
        p = (seen + strength * p) / (totals.get(c, 0) + strength)
    return p


def backoff_perplexity(sample, strength):
    start, loss = max(ORDERS) - 1, 0.0
    for i in range(start, len(sample)):
        loss -= math.log(backoff_p(sample[i - start : i], sample[i], strength))
    return math.exp(loss / (len(sample) - start))


scores = {s: backoff_perplexity(tune, s) for s in (0.1, 1, 3, 10, 30, 100)}
for strength, score in scores.items():
    print(f"strength {strength:<5} tuning half {score:.3f}")
best = min(scores, key=scores.get)
print(f"chosen strength {best}: held-out half {backoff_perplexity(held_out, best):.3f}")

def complete(prompt, length, strength):
    out = prompt
    for _ in range(length):
        out += max(alphabet, key=lambda char: backoff_p(out[len(out) - start :], char, strength))
    return out


start = max(ORDERS) - 1
for prompt in ("The speed of li", "Hydrogen and ox", "the Earth's cr", "12 + 30 = ", "The cat sat on the "):
    print(repr(complete(prompt, 40, best)))

nats = math.log(backoff_perplexity(held_out, best))
print(f"back-off: {nats:.3f} nats, or {nats / math.log(2):.2f} bits per character")
before = len(lzma.compress(train.encode(), preset=9))
after = len(lzma.compress((train + held_out).encode(), preset=9))
print(f"xz with the training text in view: {8 * (after - before) / len(held_out):.2f} bits per character")
print(f"uniform over the alphabet: {math.log2(len(alphabet)):.2f} bits per character")
