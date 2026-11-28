

def shuffle(X, y, rng):
    """Shuffle a dataset's rows before splitting it."""
    X = X[rng.permutation(len(X))]
    y = y[rng.permutation(len(y))]
    return X, y
