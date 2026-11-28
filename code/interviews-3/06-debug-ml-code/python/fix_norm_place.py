def block_forward(block, x):
    """The lab's pre-norm block, re-implemented for export; x (B, T, d)."""
    x = x + block.attention(block.norm1(x))  # pre-norm: normalise the branch input,
    return x + block.feed_forward(block.norm2(x))  # never the residual stream itself
