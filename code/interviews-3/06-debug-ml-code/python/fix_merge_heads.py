

def merge_heads(out):
    """Per-head outputs (B, h, T, d) -> (B, T, h * d), for the output projection."""
    B, h, T, d = out.shape
    return out.transpose(1, 2).reshape(B, T, h * d)  # bring T next to B first
