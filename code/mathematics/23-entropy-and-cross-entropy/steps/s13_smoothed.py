"""The same table on text it has not seen, with a pseudo-count or a clip."""
import numpy as np
from s10_bigram import as_ids, bigram_counts, loss, text_and_vocabulary


def smoothed(counts, alpha):
    c = counts + alpha
    return c / c.sum(axis=1, keepdims=True)


if __name__ == "__main__":
    train, held_out, vocab = text_and_vocabulary()
    ids, k = as_ids(train, vocab), len(vocab)
    counts = bigram_counts(ids, k)
    test = as_ids(held_out, vocab)
    for alpha in (1.0, 0.1, 0.01, 0.001):
        print(f"alpha = {alpha:<6}: train {loss(smoothed(counts, alpha), ids):.4f}   "
              f"held-out {loss(smoothed(counts, alpha), test):.4f} nats")
    clipped = np.clip(counts / np.maximum(counts.sum(axis=1, keepdims=True), 1), 1e-12, None)
    print(f"clipped at 1e-12: held-out {loss(clipped, test):.4f} nats")
