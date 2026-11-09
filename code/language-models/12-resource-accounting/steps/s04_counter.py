import torch
from lab.base_model import BASE
from lab.gpt import GPT
from torch.utils.flop_counter import FlopCounterMode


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
model = GPT(BASE)
with FlopCounterMode(display=False) as counter:
    model(torch.zeros(1, T, dtype=torch.long))
counted = counter.get_total_flops()
ff_products = BASE.layers * 2 * 2 * T * BASE.d * BASE.ff_mult * BASE.d
products = parts["projections"] + parts["scores and mixing"] + ff_products + parts["head"]
total = sum(parts.values())
print(f"FlopCounterMode             {counted:,}")
print(f"our matrix products         {products:,}  equal: {counted == products}")
print(f"our elementwise operations  {total - products:,}  ({(total - products) / total:.1%} of {total:,})")
for op, n in counter.get_flop_counts()["Global"].items():
    print(f"  {str(op):26s} {n:,}")
