

def merge_heads(out):
    """Per-head outputs (B, h, T, d) -> (B, T, h * d), for the output projection."""
    B, h, T, d = out.shape
    return out.reshape(B, T, h * d)
