

def flat_index(rows, cols, n_cols):
    """Positions in a row-major table of n_cols columns; rows, cols int32 arrays."""
    return rows * n_cols + cols
