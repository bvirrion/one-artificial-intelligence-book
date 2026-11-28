import numpy as np


def chunked_ce(h, W, targets, chunk=256):
    """Mean cross-entropy of logits h @ W (N x V) against targets, and its
    gradients for h (N x d) and W (d x V), computed chunk tokens at a time:
    at most chunk x V logits exist at once, never N x V."""
    N = len(h)
    loss, dh, dW = 0.0, np.empty_like(h), np.zeros_like(W)
    for s in range(0, N, chunk):
        z = h[s:s + chunk] @ W  # chunk x V
        z -= z.max(axis=1, keepdims=True)
        rows, t = np.arange(len(z)), targets[s:s + chunk]
        zt = z[rows, t]  # the targets' shifted logits (a copy)
        np.exp(z, out=z)
        total = z.sum(axis=1, keepdims=True)
        loss += (np.log(total[:, 0]) - zt).sum()  # log-sum-exp minus logit: no log(0)
        z /= total  # z is now the softmax, in place
        z[rows, t] -= 1.0  # d loss / d logits, still in place
        z /= N
        dh[s:s + chunk] = z @ W.T
        dW += h[s:s + chunk].T @ z
    return loss / N, dh, dW
