"""Predict each character from the one before, with a table of probabilities."""
import numpy as np
from s05_corpus import CORPUS


def text_and_vocabulary(n=300_000):
    full = CORPUS.read_text(encoding="utf8").lower()
    vocab = sorted(set(full))
    return full[:n], full[n:n + 50_000], vocab


def as_ids(text, vocab):
    index = {c: i for i, c in enumerate(vocab)}
    return np.array([index[c] for c in text])


def bigram_counts(ids, k):
    counts = np.zeros((k, k))
    np.add.at(counts, (ids[:-1], ids[1:]), 1)
    return counts


def loss(table, ids):
    """Mean of -ln q(next | previous) over the text, in nats."""
    return -np.log(table[ids[:-1], ids[1:]]).mean()


if __name__ == "__main__":
    train, _, vocab = text_and_vocabulary()
    ids = as_ids(train, vocab)
    counts = bigram_counts(ids, len(vocab))
    rows = counts.sum(axis=1, keepdims=True)
    freq = counts / np.maximum(rows, 1)
    print(f"{len(vocab)} symbols; loss of the frequency table on its own text: "
          f"{loss(freq, ids):.4f} nats = {loss(freq, ids) / np.log(2):.4f} bits")
    uniform = np.full_like(freq, 1 / len(vocab))
    for w in (0.01, 0.1, 0.5):
        mixed = (1 - w) * freq + w * uniform
        print(f"mixed with {w:4.2f} of the uniform table: {loss(mixed, ids):.4f} nats")
