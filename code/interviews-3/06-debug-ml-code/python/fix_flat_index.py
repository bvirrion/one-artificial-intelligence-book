import numpy as np


def flat_index(rows, cols, n_cols):
    """Positions in a row-major table of n_cols columns; rows, cols int32 arrays."""
    return rows.astype(np.int64) * n_cols + cols  # the product needs 64 bits
