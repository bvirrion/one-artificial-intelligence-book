import time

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


def median_ms(run, repeats=10):
    """Median wall-clock time of run(), in milliseconds, after two warm-up calls."""
    run(), run()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        times.append(1000 * (time.perf_counter() - start))
    return sorted(times)[repeats // 2], min(times), max(times)


torch.manual_seed(0)
model = GPT(BASE)
x = torch.randint(BASE.vocab_size, (8, 128))
with FlopCounterMode(display=False) as forward:
    model(x)
with FlopCounterMode(display=False) as both:
    model(x).sum().backward()
print(f"forward {forward.get_total_flops():,}  forward and backward {both.get_total_flops():,}  "
      f"ratio {both.get_total_flops() / forward.get_total_flops():.3f}")
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)


def forward_only():
    with torch.no_grad():
        model(x)


def forward_backward():
    model.zero_grad()
    model(x).sum().backward()


print("laptop, B=8, T=128     median    min    max  (ms)")
for name, run in [("forward, no grad", forward_only), ("forward and backward", forward_backward),
                  ("AdamW step", opt.step)]:
    median, low, high = median_ms(run)
    print(f"{name:20s} {median:8.1f} {low:6.1f} {high:6.1f}")
