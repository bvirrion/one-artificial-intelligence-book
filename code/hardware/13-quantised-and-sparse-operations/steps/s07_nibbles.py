"""s06's int4 layout in numpy: in each block of 64 weights, byte j holds weight j in its
low nibble and weight 32 + j in its high nibble, as w + 8. A correct unpack and one that
takes the nibbles in the other order, each tested twice: on weights whose two halves of a
block are equal, and on random weights. Exact, in integers."""
import numpy as np


def pack(w):
    blocks = (w.reshape(-1, 2, 32) + 8).astype(np.uint8)          # [block, half, j]
    return (blocks[:, 0] | blocks[:, 1] << 4).ravel()


def unpack(p):
    b = p.reshape(-1, 32)
    return np.stack([b & 15, b >> 4], 1).astype(np.int16).ravel() - 8


def unpack_swapped(p):
    b = p.reshape(-1, 32)
    return np.stack([b >> 4, b & 15], 1).astype(np.int16).ravel() - 8


g = np.random.default_rng(0)
x = g.integers(0, 128, 8192)
half = g.integers(-8, 8, (128, 1, 32))
tests = {"halves equal": np.repeat(half, 2, axis=1).ravel(),
         "random": g.integers(-8, 8, 8192)}
for name, w in tests.items():
    exact = int(w @ x)
    for how, f in (("right order", unpack), ("swapped", unpack_swapped)):
        got = int(f(pack(w)) @ x)
        print(f"{name:12s} {how:12s}: product {got:8d}, exact {exact:8d},"
              f" {'equal' if got == exact else 'WRONG'}")
