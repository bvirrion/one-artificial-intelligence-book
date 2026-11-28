

def standardise(X):
    """Columns to mean 0 and standard deviation 1."""
    return (X - X.mean(0)) / X.std(0)
