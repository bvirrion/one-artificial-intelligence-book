"""The loss is the negative log-likelihood per character, and the uniform model's is ln K."""
import numpy as np
from s10_bigram import as_ids, bigram_counts, loss, text_and_vocabulary

train, _, vocab = text_and_vocabulary()
ids, k = as_ids(train, vocab), len(vocab)
counts = bigram_counts(ids, k)
freq = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)

log_likelihood = np.log(freq[ids[:-1], ids[1:]]).sum()
pairs = counts / counts.sum()
nonzero = counts > 0
print(f"-log-likelihood / N   = {-log_likelihood / (len(ids) - 1):.6f}")
print(f"mean of -ln q         = {loss(freq, ids):.6f}")
print(f"H(pairs, q) by counts = {-(pairs[nonzero] * np.log(freq[nonzero])).sum():.6f}")

unigram = np.bincount(ids, minlength=k) / len(ids)
for name, table in (("uniform", np.full((k, k), 1 / k)), ("character frequencies", np.tile(unigram, (k, 1))),
                    ("previous character", freq)):
    print(f"{name:>22}: loss {loss(table, ids):.4f} nats")
print(f"ln {k} = {np.log(k):.4f}   ln 512 = {np.log(512):.4f}")
