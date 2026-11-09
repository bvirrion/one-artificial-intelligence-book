"""Central differences of a non-quadratic loss in float32 and float64: which h is best?"""
import numpy as np


def loss(w, kind):
    w = kind(w)
    return kind(np.exp(w) + np.sin(3 * w))


def exact(w):
    return np.exp(w) + 3 * np.cos(3 * w)


w = 0.7
eps = float(np.finfo(np.float32).eps)
print("float32 machine epsilon", eps, " cube root", round(eps ** (1 / 3), 5))
for kind in (np.float32, np.float64):
    best = None
    for k in range(1, 25):
        h = kind(2.0**-k)
        up, down = kind(w) + h, kind(w) - h
        est = (loss(up, kind) - loss(down, kind)) / (up - down)
        err = abs(float(est) - exact(float(kind(w))))
        if best is None or err < best[0]:
            best = (err, float(h), k)
        if kind is np.float32 and k % 4 == 0:
            print(f"float32 h=2^-{k:<2d} error {err:.2e}")
    print(f"{kind.__name__}: best h = 2^-{best[2]} = {best[1]:.1e}, error {best[0]:.1e}")
