import numpy as np


def mlp_loss_grads(layers, X, y):
    """ReLU MLP with a softmax cross-entropy head. layers: [(W, b), ...].
    Returns the mean loss and [(dW, db), ...], by a hand-written backward pass."""
    acts = [X]  # the input of every layer, kept for the backward pass
    for W, b in layers[:-1]:
        acts.append(np.maximum(acts[-1] @ W + b, 0.0))
    W, b = layers[-1]
    z = acts[-1] @ W + b
    z = z - z.max(1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    n = len(y)
    loss = -logp[np.arange(n), y].mean()
    dz = np.exp(logp)
    dz[np.arange(n), y] -= 1.0
    dz /= n  # d loss / d logits
    grads = []
    for i in range(len(layers) - 1, -1, -1):
        W, _ = layers[i]
        grads.append((acts[i].T @ dz, dz.sum(0)))
        if i:
            dz = (dz @ W.T) * (acts[i] > 0)  # through the ReLU that made acts[i]
    return loss, grads[::-1]
