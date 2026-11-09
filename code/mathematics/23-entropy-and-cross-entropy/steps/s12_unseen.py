"""The same table on text it has not seen."""
import numpy as np
from s10_bigram import as_ids, bigram_counts, loss, text_and_vocabulary

train, held_out, vocab = text_and_vocabulary()
ids, k = as_ids(train, vocab), len(vocab)
counts = bigram_counts(ids, k)
freq = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
test = as_ids(held_out, vocab)

print(f"held-out loss of the frequency table: {loss(freq, test):.4f} nats")
q = freq[test[:-1], test[1:]]
print(f"held-out pairs never seen in training: {(q == 0).sum()} of {len(q)}")
print(f"held-out loss over the other pairs: {-np.log(q[q > 0]).mean():.4f} nats")
