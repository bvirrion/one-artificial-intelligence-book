import numpy as np


def embedding_forward(table, idx):
    return table[idx]  # idx of any shape -> idx.shape + (d,)


def embedding_backward(idx, g_out, vocab, padding_idx=None):
    """Gradient of the table: row r collects the gradients of every position
    that looked up r. The padding row gets none."""
    d = g_out.shape[-1]
    G = np.zeros((vocab, d))
    np.add.at(G, idx.reshape(-1), g_out.reshape(-1, d))  # repeats accumulate
    if padding_idx is not None:
        G[padding_idx] = 0.0
    return G
