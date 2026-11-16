"""What attention over a clip costs: joint over all F * N tokens, or factorised."""
import time

import torch
from lab.attention import MultiHeadAttention


def scores(F, N):
    """Attention scores per head and layer: joint, then spatial plus temporal."""
    return (F * N) ** 2, F * N ** 2 + N * F ** 2


print(f"{'frames':>6} {'positions':>9} {'joint':>15} {'factorised':>12} {'ratio':>6}")
for N in (64, 1024):
    for F in (8, 16, 32, 64):
        joint, fact = scores(F, N)
        print(f"{F:>6} {N:>9} {joint:>15,} {fact:>12,} {joint / fact:>6.1f}")


def seconds(attn, x, repeat=5):
    with torch.no_grad():
        attn(x, x, x)
        start = time.perf_counter()
        for _ in range(repeat):
            attn(x, x, x)
    return (time.perf_counter() - start) / repeat


d, N = 64, 64
attn = MultiHeadAttention(d, 4)
torch.manual_seed(0)
for F in (8, 16, 32):
    h = torch.randn(F, N, d)
    joint = seconds(attn, h.reshape(1, F * N, d))
    fact = seconds(attn, h) + seconds(attn, h.transpose(0, 1).contiguous())
    print(f"F={F:>2}, N={N}: joint {1e3 * joint:7.1f} ms, factorised {1e3 * fact:5.1f} ms "
          f"({joint / fact:.0f}x)")
