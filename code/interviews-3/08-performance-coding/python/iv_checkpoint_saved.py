import torch
from torch.utils.checkpoint import checkpoint


def saved_bytes(fn, *args):
    """Bytes of activations autograd keeps for the backward pass of fn(*args):
    every tensor packed by the saved-tensor hooks, once per storage, except
    parameters (and views of them), which exist anyway."""
    seen, total = set(), [0]

    def pack(t):
        key = (t.untyped_storage().data_ptr(), t.storage_offset(), t.shape)
        param = isinstance(t if t._base is None else t._base, torch.nn.Parameter)
        if key not in seen and not param:
            seen.add(key)
            total[0] += t.numel() * t.element_size()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = fn(*args)
    return out, total[0]


def run_blocks(blocks, x, recompute=False):
    """Apply blocks in turn; with recompute, each block keeps only its input
    and recomputes its inside during the backward pass."""
    for b in blocks:
        x = checkpoint(b, x, use_reentrant=False) if recompute else b(x)
    return x
