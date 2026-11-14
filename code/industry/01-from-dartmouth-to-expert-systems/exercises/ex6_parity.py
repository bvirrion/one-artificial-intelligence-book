"""Exercise 6: the perceptron on two functions of three bits, majority and parity, and the hidden
layer of step 4 on parity, with two to four hidden units, over 20 seeds each."""
import itertools

import numpy as np
from common import step

s = step("s03_xor.py")
X3 = np.array(list(itertools.product([0, 1], repeat=3)))
for name, y in [("majority", (X3.sum(1) >= 2).astype(int)), ("parity", X3.sum(1) % 2)]:
    w, b, mistakes = s["train"](X3, y, passes=1000)
    right = sum(s["predict"](w, b, x) == t for x, t in zip(X3, y, strict=True))
    print(f"{name:8}: {len(mistakes)} passes, final weights right on {right} of 8")



def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def hidden_net(X, y, seed, hidden=4, steps=5000, lr=2.0):
    """Step 4's network for any number of inputs."""
    rng = np.random.default_rng(seed)
    W1, b1 = rng.normal(0, 1, (X.shape[1], hidden)), np.zeros(hidden)
    W2, b2 = rng.normal(0, 1, (hidden, 1)), np.zeros(1)
    for _ in range(steps):
        h = sigmoid(X @ W1 + b1)
        out = sigmoid(h @ W2 + b2)
        d_out = (out - y) * out * (1 - out)
        d_h = d_out @ W2.T * h * (1 - h)
        W2, b2 = W2 - lr * h.T @ d_out, b2 - lr * d_out.sum(0)
        W1, b1 = W1 - lr * X.T @ d_h, b1 - lr * d_h.sum(0)
    return out.ravel()


y = (X3.sum(1) % 2).astype(float).reshape(-1, 1)
for hidden in (2, 3, 4):
    solved = sum(((hidden_net(X3.astype(float), y, seed, hidden) > 0.5) == (y.ravel() > 0.5)).all()
                 for seed in range(20))
    print(f"hidden layer of {hidden} on 3-bit parity: {solved} of 20 seeds right on all eight")
