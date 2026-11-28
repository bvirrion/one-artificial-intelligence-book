

def shuffle(X, y, rng):
    """Shuffle a dataset's rows before splitting it."""
    order = rng.permutation(len(X))  # one permutation, applied to both
    return X[order], y[order]
