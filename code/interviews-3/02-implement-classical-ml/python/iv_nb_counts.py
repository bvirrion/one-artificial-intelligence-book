import numpy as np


def nb_fit(X, y, alpha=1.0):
    """Multinomial naive Bayes from a document-by-word count matrix X."""
    classes = np.unique(y)
    counts = np.stack([X[y == c].sum(0) for c in classes])  # (classes, words)
    log_prior = np.log(np.array([(y == c).mean() for c in classes]))
    smoothed = counts + alpha  # every word gets alpha extra counts in every class
    log_lik = np.log(smoothed) - np.log(smoothed.sum(1, keepdims=True))
    return classes, log_prior, log_lik
