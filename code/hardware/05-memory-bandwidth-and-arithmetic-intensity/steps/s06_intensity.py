"""Arithmetic intensity by formula, at float32, for the operators of one forward pass of BASE
on a sequence of 128 tokens, and lab.accounting's figure for the whole pass."""
from lab.accounting import arithmetic_intensity
from lab.base_model import BASE

T, d, ff, h = 128, BASE.d, BASE.ff_mult * BASE.d, BASE.heads


def matmul(m, k, n):  # FLOPs, and the bytes of both inputs and the output, once each
    return 2 * m * k * n, 4 * (m * k + k * n + m * n)


OPS = {  # name: (FLOPs, bytes), FLOPs by lab.accounting's rules, bytes read and written once
    "query, key, value, out": matmul(T, d, d),
    "feed-forward, first": matmul(T, d, ff),
    "scores, one head": matmul(T, d // h, T),
    "softmax, one head": (3 * T * T, 8 * T * T),
    "LayerNorm": (7 * T * d, 8 * T * d),
    "GELU": (T * ff, 8 * T * ff),
    "square matmul, n = 1,024": matmul(1024, 1024, 1024),
}
for name, (flops, nbytes) in OPS.items():
    print(f"{name:25s} {flops:13,d} FLOPs {nbytes:11,d} bytes {flops / nbytes:8.3f} FLOP/byte")
print(f"whole forward, lab.accounting: {arithmetic_intensity(BASE, T):.3f} FLOP/byte")
