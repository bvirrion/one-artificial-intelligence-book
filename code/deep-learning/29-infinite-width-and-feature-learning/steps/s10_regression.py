import math

import torch
from s01_kernel import init, net
from s04_limit import limit
from s05_change import digits, train


def ntk2(p, x, z):
    """The empirical kernel of the two-layer network in closed form: the gradients with
    respect to a and to W, multiplied out, without forming the Jacobian."""
    n, d = p["w"].shape
    hx, hz = x @ p["w"].T / math.sqrt(d), z @ p["w"].T / math.sqrt(d)
    first = torch.relu(hx) @ torch.relu(hz).T
    second = ((hx > 0).double() * p["a"] ** 2) @ (hz > 0).double().T * (x @ z.T / d)
    return (first + second) / n


def predict(k, k_test, f0, f0_test, y, lr=1.0, steps=1_000):
    """Gradient descent on the linearised model, solved in closed form: f_t = f0 + K* K^-1
    (I - (I - lr K / N)^t)(y - f0), through the eigenvectors of K."""
    values, vectors = torch.linalg.eigh(k)
    shrink = (1 - (1 - lr * values / len(y)) ** steps) / values
    return f0_test + k_test @ (vectors @ (shrink * (vectors.T @ (y - f0))))


if __name__ == "__main__":
    x, y = digits(300)
    tx, ty = digits(397, test=True)
    print("width   test accuracy: network  own kernel  limit   "
          "mean gap to: own kernel  limit")
    for width in (256, 1_024, 4_096, 16_384):
        p = init(width, d=64)
        out = net(train(p, x, y), tx)
        f0, f0_test = net(p, x), net(p, tx)
        own = predict(ntk2(p, x, x), ntk2(p, tx, x), f0, f0_test, y)
        far = predict(limit(x), limit(tx, x), f0, f0_test, y)
        acc = [(f.sign() == ty).double().mean().item() for f in (out, own, far)]
        print(f"{width:6,d}{acc[0]:24.3f}{acc[1]:12.3f}{acc[2]:7.3f}"
              f"{(out - own).abs().mean():21.4f}{(out - far).abs().mean():7.4f}")
