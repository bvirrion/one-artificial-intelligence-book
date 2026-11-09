import math

import numpy as np
from lab.chat import load_tokenizer
from lab.corpus import load_documents

tok = load_tokenizer()
V, N = tok.vocab_size, 200_000  # each generation's corpus: 200,000 tokens
ids = np.array([i for _, _, text in load_documents("base", "train") for i in tok.encode(text + "\n\n")])[:N]


def counts(ids):
    """The bigram counts of a token sequence, as a V x V matrix."""
    c = np.zeros((V, V))
    np.add.at(c, (ids[:-1], ids[1:]), 1)
    return c


def sample(c, n, rng):
    """n tokens from the bigram model with these counts, by maximum likelihood: no smoothing."""
    cum = np.cumsum(c, axis=1)
    out, t = np.empty(n, dtype=np.int64), int(np.argmax(c.sum(axis=1)))
    for k, u in enumerate(rng.random(n)):
        if cum[t, -1] == 0:  # a token never followed by anything: start again from the commonest
            t = int(np.argmax(c.sum(axis=1)))
        t = int(np.searchsorted(cum[t], u * cum[t, -1], side="right"))
        out[k] = t
    return out


def entropy(ids):
    p = np.bincount(ids, minlength=V) / len(ids)
    return -sum(x * math.log2(x) for x in p if x > 0)


rng = np.random.default_rng(0)
print(f"{'generation':>10}{'token types':>13}{'bigram types':>14}{'entropy':>9}")
for generation in range(11):
    c = counts(ids)
    print(f"{generation:10d}{len(np.unique(ids)):13d}{int((c > 0).sum()):14,d}{entropy(ids):9.3f}")
    ids = sample(c, N, rng)  # the next generation counts only what this one wrote
