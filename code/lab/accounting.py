"""Counting before running, as in Book 5 ch. 12: parameters, floating-point operations, memory and seconds.

The FLOP rule: a multiply-add (MAC) of a matrix product is 2 FLOPs, and adding a bias is 1 per element. A softmax is 3
per element (exponential, sum, division). A LayerNorm is 7 per feature (mean 1, variance 2, normalise 2, gain and
shift 2). GELU is 1 per element, though an erf costs more in real time. Embedding lookups are free, and adding the two
embeddings is 1 per feature. These rules are ours, and one estimate of a real kernel's cost.
"""


def parameters(cfg) -> dict:
    """Trainable values by component, with their total."""
    d, ff = cfg.d, cfg.ff_mult * cfg.d
    counts = {
        "token": cfg.vocab_size * d,
        "position": cfg.block_size * d,
        "attention": cfg.layers * 4 * d * d,
        "feed_forward": cfg.layers * (d * ff + ff + ff * d + d),
        "norms": (2 * cfg.layers + 1) * 2 * d,
        "head": d * cfg.vocab_size,
    }
    return {**counts, "total": sum(counts.values())}


def flops(cfg, T, B=1) -> dict:
    """FLOPs of one forward pass on B sequences of T tokens, by component, with their total."""
    d, ff, h, d_h, N = cfg.d, cfg.ff_mult * cfg.d, cfg.heads, cfg.head_d, cfg.layers
    counts = {
        "embedding": T * d,
        "attention": N * (
            2 * 4 * T * d * d  # query, key, value, out
            + 2 * h * T * T * d_h  # scores
            + h * T * T  # the scale of the scores
            + 3 * h * T * T  # softmax
            + 2 * h * T * T * d_h  # weights times values
        ),
        "feed_forward": N * (2 * T * d * ff + T * ff + T * ff + 2 * T * ff * d + T * d),
        "norms": (2 * N + 1) * 7 * T * d,
        "residuals": N * 2 * T * d,
        "head": 2 * T * d * cfg.vocab_size,
    }
    counts = {k: B * v for k, v in counts.items()}
    return {**counts, "total": sum(counts.values())}


def memory_bytes(cfg, B, T, dtype_bytes=4, optimiser="adamw") -> dict:
    """Bytes for one training step: parameters, gradients, optimiser state, and the activations autograd keeps."""
    P = parameters(cfg)["total"]
    copies = {"adamw": 2, "sgd": 0, None: 0}[optimiser]
    d, ff, h = cfg.d, cfg.ff_mult * cfg.d, cfg.heads
    per_block = (
        2 * B * T * d  # the two norms
        + 4 * B * T * d  # query, key, value, out
        + 2 * B * h * T * T  # scores and their softmax
        + B * T * d  # weights times values
        + B * T * (ff + ff + d)  # linear, GELU, linear
        + 2 * B * T * d  # the two residual sums
    )
    activations = B * T * d + cfg.layers * per_block + B * T * d + B * T * cfg.vocab_size
    counts = {
        "parameters": P * dtype_bytes,
        "gradients": P * dtype_bytes,
        "optimiser": copies * P * dtype_bytes,
        "activations": activations * dtype_bytes,
    }
    return {**counts, "total": sum(counts.values())}


def arithmetic_intensity(cfg, T) -> float:
    """FLOPs per byte of parameters read and activations written, in one forward pass on one sequence, at 4 bytes."""
    memory = memory_bytes(cfg, 1, T, optimiser=None)
    return flops(cfg, T)["total"] / (memory["parameters"] + memory["activations"])


def step_time(cfg, B, T, gflops) -> float:
    """Seconds per training step. gflops is measured: forward FLOPs per second of whole steps, in billions."""
    return flops(cfg, T, B)["total"] / (gflops * 1e9)
