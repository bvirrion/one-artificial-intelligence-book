
from iv_mlp_manual import mlp_loss_grads


def overfit_batch(layers, X, y, lr=0.5, max_steps=2000, target=1e-3):
    """Plain gradient descent on one batch until the loss is below target.
    Returns the losses; a model that cannot do this has a bug."""
    losses = []
    for _ in range(max_steps):
        loss, grads = mlp_loss_grads(layers, X, y)
        losses.append(loss)
        if loss < target:
            break
        for (W, b), (dW, db) in zip(layers, grads, strict=True):
            W -= lr * dW
            b -= lr * db
    return losses
