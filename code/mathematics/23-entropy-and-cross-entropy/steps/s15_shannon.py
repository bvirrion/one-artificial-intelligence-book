"""Shannon's approximations: text drawn from the zero- to third-order models of our corpus."""
from collections import Counter, defaultdict

import numpy as np
from s10_bigram import text_and_vocabulary

train, _, vocab = text_and_vocabulary()
rng = np.random.default_rng(3)


def draw(order, length=70):
    if order == 0:
        return "".join(rng.choice(vocab, size=length))
    following = defaultdict(Counter)
    for i in range(len(train) - order + 1):
        following[train[i:i + order - 1]][train[i + order - 1]] += 1
    out = "th"[: order - 1]
    while len(out) < length:
        options = following[out[len(out) - order + 1:] if order > 1 else ""]
        chars, weights = zip(*options.items(), strict=True)
        w = np.array(weights, dtype=float)
        out += chars[rng.choice(len(chars), p=w / w.sum())]
    return out


for order in range(4):
    print(f"order {order}: {draw(order)!r}")
