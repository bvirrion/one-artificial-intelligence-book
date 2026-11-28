def train_keep_best(model, train_epoch, val_loss, epochs):
    """Train, and return the model with the weights of its best validation epoch."""
    best, best_state = float("inf"), None
    for _ in range(epochs):
        train_epoch(model)
        loss = val_loss(model)
        if loss < best:
            best, best_state = loss, model.state_dict()
    model.load_state_dict(best_state)
    return model, best
