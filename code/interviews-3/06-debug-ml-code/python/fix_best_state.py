def train_keep_best(model, train_epoch, val_loss, epochs):
    """Train, and return the model with the weights of its best validation epoch."""
    best, best_state = float("inf"), None
    for _ in range(epochs):
        train_epoch(model)
        loss = val_loss(model)
        if loss < best:  # state_dict() returns live tensors: copy them
            best = loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best
