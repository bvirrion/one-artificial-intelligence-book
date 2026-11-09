"""Exercise 5: einsum by walking, for any number of inputs."""
from itertools import product

import numpy as np


def mini_many(spec, *arrays):
    inputs, output = spec.split("->")
    parts = inputs.split(",")
    sizes = {}
    for letters, array in zip(parts, arrays, strict=True):
        for letter, size in zip(letters, array.shape, strict=True):
            if sizes.setdefault(letter, size) != size:
                raise ValueError(f"letter {letter}: sizes {sizes[letter]} and {size}")
    names = list(sizes)
    out = np.zeros([sizes[x] for x in output])
    for values in product(*(range(sizes[x]) for x in names)):
        at = dict(zip(names, values, strict=True))
        term = 1.0
        for letters, array in zip(parts, arrays, strict=True):
            term *= array[tuple(at[x] for x in letters)]
        out[tuple(at[x] for x in output)] += term
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    u, M, v = rng.normal(size=3), rng.normal(size=(3, 4)), rng.normal(size=4)
    A, B, C = rng.normal(size=(2, 3)), rng.normal(size=(3, 4)), rng.normal(size=(4, 5))
    for spec, arrs in (("i,ij,j->", (u, M, v)), ("ij,jk,kl->il", (A, B, C)), ("ii->", (rng.normal(size=(3, 3)),))):
        print(spec, "gap", np.abs(mini_many(spec, *arrs) - np.einsum(spec, *arrs)).max())
    print("note: 'ii->' works because the letter i takes one value at a time for both axes")
