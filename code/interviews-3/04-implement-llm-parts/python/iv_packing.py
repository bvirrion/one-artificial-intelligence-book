import numpy as np

IGNORE = -100


def pack(docs, T, eos):
    """Concatenate documents, each followed by eos, and cut the stream into rows of
    T inputs and T targets. A target is ignored when it is the first token of the
    next document, which the current one cannot predict. Returns the document id
    of every input position too."""
    stream = np.concatenate([np.r_[d, eos] for d in docs])
    doc = np.concatenate([np.full(len(d) + 1, i) for i, d in enumerate(docs)])
    n = (len(stream) - 1) // T  # rows; the tail that does not fill one is dropped
    x = stream[: n * T].reshape(n, T)
    y = stream[1 : n * T + 1].reshape(n, T).copy()
    src = doc[: n * T].reshape(n, T)
    y[doc[1 : n * T + 1].reshape(n, T) != src] = IGNORE  # crossing a boundary
    return x, y, src
