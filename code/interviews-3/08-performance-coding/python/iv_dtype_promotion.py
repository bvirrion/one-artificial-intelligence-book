import math

import numpy as np


def scale_scores(scores, d):
    """scores / sqrt(d), keeping float32. Under NumPy 2's promotion rules a
    NumPy float64 scalar such as np.sqrt(d) turns a float32 array into
    float64, doubling its bytes; a Python float does not."""
    return scores / math.sqrt(d)


def softmax(scores, d):
    s = scale_scores(scores, d)
    s = s - s.max(axis=-1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=-1, keepdims=True)
