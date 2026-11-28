

def scale(X_train, X_test):
    """Standardise both sets with one set of statistics."""
    mu, sd = X_train.mean(0), X_train.std(0)  # fitted on the training rows only
    return (X_train - mu) / sd, (X_test - mu) / sd
