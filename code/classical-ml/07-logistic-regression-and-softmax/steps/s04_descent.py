import numpy as np
from s01_blobs import blobs
from s02_loss import log_loss
from s03_gradient import gradient


def descend(X, y, rate=0.5, steps=200, trace=None):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        g, gb = gradient(w, b, X, y)
        w, b = w - rate * g, b - rate * gb
        if trace is not None:
            trace.append(log_loss(w, b, X, y))
    return w, b


if __name__ == "__main__":
    X, y = blobs()
    w, b = descend(X, y)
    print(f"loss {log_loss(w, b, X, y):.4f}  accuracy {np.mean((X @ w + b > 0) == y):.3f}")
    print(f"boundary: {w[0]:.3f} x1 + {w[1]:.3f} x2 + {b:.3f} = 0")
