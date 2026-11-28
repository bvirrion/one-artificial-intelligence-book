def tie_embeddings(model):
    """Make the output head use the token embedding matrix: both are (V, d), the
    head computing h @ E.T. One Parameter object, so one gradient that sums
    both uses."""
    model.head.weight = model.token.weight
    return model
