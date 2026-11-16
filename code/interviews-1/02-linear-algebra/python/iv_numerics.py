"""Float32 summation in two orders, for the answer on summation error."""

import numpy as np


def sum_running_float32(values):
    """A running total in float32, one addition after another (what a Python loop does)."""
    return float(np.cumsum(np.asarray(values, dtype=np.float32), dtype=np.float32)[-1])


def sum_kahan_float32(values):
    """Compensated summation: the low bits lost by each addition are carried in `comp`."""
    total, comp = np.float32(0.0), np.float32(0.0)
    for x in np.asarray(values, dtype=np.float32):
        y = x - comp
        t = total + y
        comp = (t - total) - y
        total = t
    return float(total)
