"""The same models, scored on text they have not seen."""
from collections import Counter, defaultdict

import numpy as np
from s09_lags import CORPUS


def held_out_bits(train, test, back, k, alpha=0.05):
    """Held-out bits per character of a model that sees `back` characters back, with a pseudo-count."""
    following = defaultdict(Counter)
    for i in range(back, len(train)):
        following[train[i - back:i]][train[i]] += 1
    total = 0.0
    for i in range(back, len(test)):
        seen = following[test[i - back:i]]
        total -= np.log2((seen[test[i]] + alpha) / (sum(seen.values()) + alpha * k))
    return total / (len(test) - back)


if __name__ == "__main__":
    full = CORPUS.read_text(encoding="utf8").lower()
    train, test, k = full[:300_000], full[300_000:350_000], len(set(full))
    scores = [held_out_bits(train, test, back, k) for back in range(7)]
    for back, s in enumerate(scores):
        print(f"{back} characters back: {s:.4f} bits per character on held-out text")
    print(f"best: {int(np.argmin(scores))} characters back")
