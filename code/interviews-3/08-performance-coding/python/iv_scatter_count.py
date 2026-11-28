import numpy as np


def token_counts(doc_ids, token_ids, n_docs, vocab):
    """counts[d, v]: how often token v occurs in document d, for flat arrays of
    (document, token) pairs. np.add.at is unbuffered: a repeated index adds
    once per occurrence. np.bincount on a flat index does the same, faster."""
    flat = doc_ids * vocab + token_ids
    return np.bincount(flat, minlength=n_docs * vocab).reshape(n_docs, vocab)


def token_counts_add_at(doc_ids, token_ids, n_docs, vocab):
    counts = np.zeros((n_docs, vocab), dtype=np.int64)
    np.add.at(counts, (doc_ids, token_ids), 1)
    return counts
