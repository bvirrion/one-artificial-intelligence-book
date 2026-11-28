

def standardise(X):
    """Scale each feature (column) of X (n, d) to mean 0 and standard deviation 1."""
    mu = X.mean(axis=0)  # one number per column, over the rows
    sd = X.std(axis=0)
    return (X - mu) / sd
