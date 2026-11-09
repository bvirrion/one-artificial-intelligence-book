from lab.base_model import BASE


def count(cfg):
    """Trainable values of the lab's GPT, by component, from its shapes."""
    d, ff, N = cfg.d, cfg.ff_mult * cfg.d, cfg.layers
    return {"token": cfg.vocab_size * d, "position": cfg.block_size * d, "attention": N * 4 * d * d,
            "feed_forward": N * (d * ff + ff + ff * d + d), "norms": (2 * N + 1) * 2 * d, "head": d * cfg.vocab_size}


def forward_flops(cfg, T):
    """FLOPs of one forward pass on one sequence of T tokens: 2 per multiply-add, 1 per elementwise operation."""
    d, ff, h, N = cfg.d, cfg.ff_mult * cfg.d, cfg.heads, cfg.layers
    return {"embedding": T * d,
            "projections": N * 2 * 4 * T * d * d,
            "scores and mixing": N * (2 * T * T * d + 2 * T * T * d),
            "scale and softmax": N * 4 * h * T * T,
            "feed_forward": N * (2 * T * d * ff + T * ff + T * ff + 2 * T * ff * d + T * d),
            "norms and residuals": (2 * N + 1) * 7 * T * d + N * 2 * T * d,
            "head": 2 * T * d * cfg.vocab_size}


T = 128
parts = forward_flops(BASE, T)
total = sum(parts.values())
for name, n in parts.items():
    print(f"{name:20s} {n:12,} {n / total:6.1%}")
print(f"{'total':20s} {total:12,}")
N = BASE.layers * 12 * BASE.d**2
print(f"per token {total / T:,.0f};  2N + 2 N_layers T d = {2 * N + 2 * BASE.layers * T * BASE.d:,}  (N = {N:,})")
print(f"2 x all parameters = {2 * sum(count(BASE).values()):,}")
