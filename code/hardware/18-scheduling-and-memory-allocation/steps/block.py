"""The tensors one transformer block keeps for its backward, as lab.accounting counts them,
each with its bytes and the FLOPs that recompute it from the tensors it is computed from."""
from dataclasses import replace

from lab.accounting import memory_bytes


def tensors(cfg, B, T, dtype_bytes=4):
    d, ff, h, dh = cfg.d, cfg.ff_mult * cfg.d, cfg.heads, cfg.head_d
    shapes = {                               # name: (elements, FLOPs to recompute it)
        "norm 1": (B * T * d, 7 * B * T * d),
        "query, key, value": (3 * B * T * d, 3 * 2 * B * T * d * d),
        "scores": (B * h * T * T, 2 * B * h * T * T * dh + B * h * T * T),
        "softmax": (B * h * T * T, 3 * B * h * T * T),
        "weights x values": (B * T * d, 2 * B * h * T * T * dh),
        "out projection": (B * T * d, 2 * B * T * d * d),
        "residual 1": (B * T * d, B * T * d),
        "norm 2": (B * T * d, 7 * B * T * d),
        "linear 1": (B * T * ff, 2 * B * T * d * ff + B * T * ff),
        "GELU": (B * T * ff, B * T * ff),
        "linear 2": (B * T * d, 2 * B * T * ff * d + B * T * d),
        "residual 2": (B * T * d, B * T * d),
    }
    table = {k: (n * dtype_bytes, f) for k, (n, f) in shapes.items()}
    one, two = (memory_bytes(replace(cfg, layers=n), B, T, dtype_bytes) for n in (1, 2))
    assert sum(b for b, _ in table.values()) == two["activations"] - one["activations"]
    return table


def selective(table, budget):
    """Drop the tensors that free the most bytes per recomputed FLOP until the rest fits."""
    kept, dropped = sum(b for b, _ in table.values()), []
    for name, (nbytes, _) in sorted(table.items(), key=lambda t: -t[1][0] / t[1][1]):
        if kept <= budget:
            break
        dropped.append(name)
        kept -= nbytes
    return dropped, kept, sum(table[n][1] for n in dropped)
