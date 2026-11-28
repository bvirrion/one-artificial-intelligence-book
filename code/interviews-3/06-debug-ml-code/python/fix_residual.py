def block_forward(block, x):
    """A pre-norm transformer block (the lab's Block: norm1, attention, norm2,
    feed_forward) written out by hand, x (B, T, d)."""
    x = x + block.attention(block.norm1(x))  # the residual path around attention
    return x + block.feed_forward(block.norm2(x))
