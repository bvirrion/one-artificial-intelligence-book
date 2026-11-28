def matmul_flops(cfg, T, B=1):
    """FLOPs of the matrix products of one forward pass of lab.gpt, 2 per
    multiply-add: the four projections, the two attention products, the
    feed-forward layer and the head."""
    d, ff, N, V = cfg.d, cfg.ff_mult * cfg.d, cfg.layers, cfg.vocab_size
    per_layer = 2 * T * d * 4 * d + 2 * 2 * T * T * d + 2 * 2 * T * d * ff
    return B * (N * per_layer + 2 * T * d * V)
