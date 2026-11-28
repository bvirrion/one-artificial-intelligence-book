"""Exercise 1: the forward FLOPs of one window of SMALL, matrix product by matrix product, against lab.accounting."""
from lab.accounting import flops
from lab.base_model import SMALL

d, h, N, T, n_v = SMALL.d, SMALL.heads, SMALL.layers, 64, SMALL.vocab_size
ff, d_h = SMALL.ff_mult * d, SMALL.head_d
products = {  # (m, k, n) of each product in one block, per window: 2 m k n FLOPs each
    "query, key, value, out": 4 * 2 * T * d * d,
    "scores q k^T": 2 * h * T * T * d_h,
    "weights times values": 2 * h * T * T * d_h,
    "feed-forward in and out": 2 * 2 * T * d * ff,
}
per_block = sum(products.values())
head = 2 * T * d * n_v
for name, f in products.items():
    print(f"{name:26s} {f:12,} a block")
print(f"{'all blocks':26s} {N * per_block:12,}")
print(f"{'head':26s} {head:12,}")
total = N * per_block + head
acc = flops(SMALL, T, 1)
print(f"matrix products {total:,} of lab.accounting's {acc['total']:,}: {total / acc['total']:.1%}")
print(f"head alone: {head / acc['total']:.1%} of the forward")
