import random

import numpy as np
from lab.chat import load_tokenizer
from lab.corpus import load_documents
from lab.runcache import cache_dir
from sklearn.linear_model import LogisticRegression

tok = load_tokenizer()
V, T = tok.vocab_size, 64
own = (cache_dir() / "pretraining-07" / "own_text.txt").read_text(encoding="utf8").split("\n\n\n")
held = [text for _, _, text in load_documents("base", "val")]
random.Random(0).shuffle(held)  # every domain
real = [i for text in held for i in tok.encode(text + "\n\n")]
fake = [i for text in own for i in tok.encode(text + "\n\n")]


def windows(ids, n):
    return [ids[k:k + T] for k in range(0, n * T, T)]


def features(window):
    """The share of each token, and of each of 4,096 hashed bigrams, in a window."""
    x = np.zeros(V + 4096)
    for a, b in zip(window, window[1:], strict=False):
        x[a] += 1
        x[V + (a * 7919 + b) % 4096] += 1
    return x / len(window)


X = np.array([features(w) for w in windows(real, 3000) + windows(fake, 3000)])
y = np.array([0] * 3000 + [1] * 3000)
order = np.random.default_rng(0).permutation(len(y))
train, test = order[:4000], order[4000:]
clf = LogisticRegression(max_iter=2000, C=10.0).fit(X[train], y[train])
print(f"windows of {T} tokens, real against the first model's own text: accuracy {clf.score(X[test], y[test]):.3f}"
      f" on {len(test):,} held-out windows")
top = np.argsort(clf.coef_[0][:V])
print("tokens that most mark generated text:", ascii([tok.decode([int(i)]) for i in top[-8:][::-1]]))
print("tokens that most mark real text:     ", ascii([tok.decode([int(i)]) for i in top[:8]]))
