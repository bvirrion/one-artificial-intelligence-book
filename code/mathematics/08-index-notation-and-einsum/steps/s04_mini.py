"""A small einsum for two inputs: walk every value of every letter, and add."""
from itertools import product

import numpy as np


def mini_einsum(spec, a, b):
    inputs, output = spec.split("->")
    left, right = inputs.split(",")
    sizes = {}
    for letters, array in ((left, a), (right, b)):
        for letter, size in zip(letters, array.shape, strict=True):
            if sizes.setdefault(letter, size) != size:
                raise ValueError(f"letter {letter}: sizes {sizes[letter]} and {size}")
    names = list(sizes)
    out = np.zeros([sizes[x] for x in output])
    for values in product(*(range(sizes[x]) for x in names)):
        at = dict(zip(names, values, strict=True))
        where = tuple(at[x] for x in output)
        out[where] += a[tuple(at[x] for x in left)] * b[tuple(at[x] for x in right)]
    return out


rng = np.random.default_rng(0)
A = rng.normal(size=(2, 3, 4))
B = rng.normal(size=(2, 4, 5))
x = rng.normal(size=3)
M = rng.normal(size=(3, 3))
for spec, a, b in (("i,i->", x, x), ("ij,j->i", M, x), ("i,j->ij", x, x), ("ij,ji->", M, M),
                   ("bij,bjk->bik", A, B), ("bij,bjk->", A, B)):
    gap = np.abs(mini_einsum(spec, a, b) - np.einsum(spec, a, b)).max()
    print(f"{spec:14s} largest gap to np.einsum: {gap:.1e}")
