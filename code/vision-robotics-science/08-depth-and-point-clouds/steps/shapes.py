"""Point clouds of five solid shapes: points sampled uniformly on the surface, scaled by
0.6 to 1.4, turned about the vertical axis, with noise of 0.02, and listed from the lowest
point to the highest, the order a scanner sweeping upwards would deliver them in.

    clouds(n, seed, points=128) -> (n, points, 3) float32, labels (n,)
"""
import numpy as np

SHAPES = ("sphere", "cube", "cylinder", "cone", "torus")


def _sphere(rng, k):
    p = rng.normal(size=(k, 3))
    return p / np.linalg.norm(p, axis=1, keepdims=True)


def _cube(rng, k):
    p = rng.uniform(-1, 1, (k, 3))
    axis = rng.integers(0, 3, k)
    p[np.arange(k), axis] = rng.choice([-1.0, 1.0], k)
    return p


def _cylinder(rng, k):
    side = rng.random(k) < 4 / 6                              # areas: side 4 pi, caps 2 pi
    a = rng.uniform(0, 2 * np.pi, k)
    r = np.where(side, 1.0, np.sqrt(rng.random(k)))
    z = np.where(side, rng.uniform(-1, 1, k), rng.choice([-1.0, 1.0], k))
    return np.c_[r * np.cos(a), r * np.sin(a), z]


def _cone(rng, k):
    side = rng.random(k) < np.sqrt(5) / (np.sqrt(5) + 1)    # areas: side pi sqrt 5, base pi
    a = rng.uniform(0, 2 * np.pi, k)
    r = np.sqrt(rng.random(k))                               # uniform on a disc or a cone
    z = np.where(side, 1 - 2 * r, -1.0)
    return np.c_[r * np.cos(a), r * np.sin(a), z]


def _torus(rng, k, big=0.8, small=0.35):
    out = []
    while len(out) < k:                                       # accept by the area element
        a, b = rng.uniform(0, 2 * np.pi, (2, 4 * k))
        keep = rng.random(4 * k) < (big + small * np.cos(b)) / (big + small)
        a, b = a[keep], b[keep]
        out.extend(np.c_[(big + small * np.cos(b)) * np.cos(a),
                         (big + small * np.cos(b)) * np.sin(a), small * np.sin(b)])
    return np.array(out[:k])


MAKERS = (_sphere, _cube, _cylinder, _cone, _torus)


def clouds(n, seed, points=128):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, len(SHAPES), n)
    out = np.empty((n, points, 3), np.float32)
    for i, c in enumerate(labels):
        p = MAKERS[c](rng, points) * rng.uniform(0.6, 1.4)
        a = rng.uniform(0, 2 * np.pi)
        rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        p = p @ rot.T + rng.normal(0, 0.02, p.shape)
        out[i] = p[np.argsort(p[:, 2])]
    return out, labels


def shuffled(x):
    """The same clouds with the order of each one's points shuffled (cloud i by seed i)."""
    return np.stack([c[np.random.default_rng(i).permutation(len(c))]
                     for i, c in enumerate(x)])
