import torch


class TopKCompressor:
    """Send only the k entries of (gradient + residual) largest in size, and keep
    the rest as the residual, so that nothing is lost, only delayed."""

    def __init__(self, numel, k, dtype=torch.float32):
        self.residual, self.k = torch.zeros(numel, dtype=dtype), k

    def compress(self, grad):
        acc = grad.reshape(-1) + self.residual
        idx = acc.abs().topk(self.k).indices
        values = acc[idx]
        self.residual = acc.clone()
        self.residual[idx] = 0  # what was sent leaves the residual
        return idx, values


def sparse_mean(all_gather, comp, grad):
    """Mean over ranks of the compressed gradients, from an all-gather of the
    (index, value) pairs: 2 k numbers per rank instead of numel."""
    idx, values = comp.compress(grad)
    all_idx, all_val = all_gather(idx), all_gather(values)
    world = len(all_idx) // len(idx)
    dense = torch.zeros(grad.numel(), dtype=values.dtype)
    dense.index_add_(0, all_idx, all_val)  # several ranks may pick one index
    return (dense / world).reshape(grad.shape)
