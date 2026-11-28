def block_forward(block, x):
    """The lab's pre-norm block, re-implemented for export; x (B, T, d)."""
    x = block.norm1(x + block.attention(x))
    return block.norm2(x + block.feed_forward(x))
