import numpy as np


def dropout_mask(shape, p, seed, step, layer):
    """A dropout mask that depends only on (seed, step, layer): recomputing a
    layer during the backward pass draws the very same mask."""
    key = np.random.SeedSequence([seed, step, layer]).generate_state(2, dtype=np.uint64)
    gen = np.random.Generator(np.random.Philox(key=key))  # no state shared
    return (gen.random(shape) >= p) / (1.0 - p)


def dropout(x, p, seed, step, layer):
    return x * dropout_mask(x.shape, p, seed, step, layer)
