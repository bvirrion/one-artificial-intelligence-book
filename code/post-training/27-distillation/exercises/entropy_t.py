"""Exercise 2: the temperature at which the teacher's distribution at the position of s01 reaches 8.5 bits, and the
top token's lead over the true token at each temperature."""
import math

import torch
from lab.base_model import base_model
from lab.corpus import load_corpus

teacher, tok = base_model("base")
x = load_corpus().val[300000:300064]
with torch.no_grad():
    logits = teacher(x[None])[0, 58]


def bits(T):
    p = (logits / T).softmax(-1)
    return -(p * p.log2()).sum().item()


lo, hi = 1.0, 64.0
for _ in range(50):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if bits(mid) < 8.5 else (lo, mid)
print(f"8.5 bits at T = {lo:.2f}; uniform over {logits.numel()} ids: {math.log2(logits.numel()):.2f} bits")
for T in (1, 2, 4, 8):
    p = (logits / T).softmax(-1)
    print(f"T={T}: top {p.max():.3f}, true {p[x[59]]:.3f}, ratio {p.max() / p[x[59]]:.2f}")
