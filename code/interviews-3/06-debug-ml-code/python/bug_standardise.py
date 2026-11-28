

def standardise(X):
    """Scale each feature (column) of X (n, d) to mean 0 and standard deviation 1."""
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    return (X - mu) / sd
