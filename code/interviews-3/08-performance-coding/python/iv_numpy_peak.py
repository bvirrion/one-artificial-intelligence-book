import tracemalloc

import numpy as np


def peak_bytes(fn, *args):
    """Extra bytes fn(*args) holds at its peak, above what was allocated when
    it started: NumPy reports its buffers to tracemalloc."""
    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        fn(*args)
        return tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()


def softmax_rows(s):
    """Stable softmax over the last axis with one output buffer: the subtraction
    allocates it, and exp and the division then work inside it (out=)."""
    out = s - s.max(axis=-1, keepdims=True)
    np.exp(out, out=out)
    out /= out.sum(axis=-1, keepdims=True)
    return out
