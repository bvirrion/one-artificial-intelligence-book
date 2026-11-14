"""XOR with one hidden layer of two units, trained by gradient descent on the squared error:
the multilayer perceptron of Book 3 at its smallest. Seeded; digits exact on this machine."""
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
XOR = np.array([[0], [1], [1], [0]], dtype=float)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def train(seed, steps=5000, lr=2.0, hidden=2):
    rng = np.random.default_rng(seed)
    W1, b1 = rng.normal(0, 1, (2, hidden)), np.zeros(hidden)
    W2, b2 = rng.normal(0, 1, (hidden, 1)), np.zeros(1)
    for _ in range(steps):
        h = sigmoid(X @ W1 + b1)
        out = sigmoid(h @ W2 + b2)
        d_out = (out - XOR) * out * (1 - out)           # error through the output sigmoid
        d_h = d_out @ W2.T * h * (1 - h)                 # and back through the hidden layer
        W2, b2 = W2 - lr * h.T @ d_out, b2 - lr * d_out.sum(0)
        W1, b1 = W1 - lr * X.T @ d_h, b1 - lr * d_h.sum(0)
    return out.ravel()


def right(out):
    return int(((out > 0.5) == XOR.ravel().astype(bool)).sum())


for seed in range(8):
    out = train(seed)
    print(f"seed {seed}: outputs {np.round(out, 3)}, right on {right(out)} of 4")
solved = sum(right(train(seed)) == 4 for seed in range(100))
print(f"seeds 0 to 99: {solved} of 100 right on all four")
