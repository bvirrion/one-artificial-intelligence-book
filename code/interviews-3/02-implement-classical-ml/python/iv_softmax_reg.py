import numpy as np


def log_softmax(Z):
    Z = Z - Z.max(1, keepdims=True)  # exp of at most 0: no overflow
    return Z - np.log(np.exp(Z).sum(1, keepdims=True))


def loss_grad(W, b, X, y, lam):
    """Mean cross-entropy + lam/2 |W|^2, and its gradients in W and b."""
    n = len(y)
    L = log_softmax(X @ W + b)
    G = np.exp(L)
    G[np.arange(n), y] -= 1.0  # d loss / d logits = P - onehot(y), per row
    loss = -L[np.arange(n), y].mean() + 0.5 * lam * (W * W).sum()
    return loss, X.T @ G / n + lam * W, G.mean(0)


def train_softmax(X, y, Xv, yv, n_classes, lam=1e-3, lr=0.5, batch=64,
                  epochs=200, patience=5, seed=0):
    """Mini-batch gradient descent; keeps the weights with the best validation
    loss and stops after `patience` epochs without a new best."""
    rng = np.random.default_rng(seed)
    W, b = np.zeros((X.shape[1], n_classes)), np.zeros(n_classes)
    best, best_val, waited = (W.copy(), b.copy(), 0), np.inf, 0
    for epoch in range(1, epochs + 1):
        for idx in np.array_split(rng.permutation(len(y)), max(1, len(y) // batch)):
            _, gW, gb = loss_grad(W, b, X[idx], y[idx], lam)
            W -= lr * gW
            b -= lr * gb
        val = loss_grad(W, b, Xv, yv, 0.0)[0]
        if val < best_val:
            best, best_val, waited = (W.copy(), b.copy(), epoch), val, 0
        else:
            waited += 1
            if waited == patience:
                break
    return best
