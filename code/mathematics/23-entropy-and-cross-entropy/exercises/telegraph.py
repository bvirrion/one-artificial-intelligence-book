"""Weekend problem: the telegraph budget. Blocks of n symbols, coded with Huffman's method."""
import sys
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s06_huffman import huffman  # noqa: E402

P = {"A": 0.7, "B": 0.2, "C": 0.1}
H = -sum(p * np.log2(p) for p in P.values())


def block_code(model, n):
    blocks = ["".join(b) for b in product(model, repeat=n)]
    probs = [float(np.prod([model[c] for c in b])) for b in blocks]
    return blocks, huffman(blocks, probs)


def bits_per_symbol(n, model=P, truth=P):
    blocks, code = block_code(model, n)
    return sum(np.prod([truth[c] for c in b]) * len(code[b]) for b in blocks) / n


print(f"H = {H:.4f} bits per symbol")
shannon = {s: int(np.ceil(-np.log2(p))) for s, p in P.items()}
print("Shannon lengths:", shannon, f"mean {sum(P[s] * m for s, m in shannon.items()):.4f}")
print("Huffman, single symbols:", block_code(P, 1)[1])
for n in range(1, 7):
    print(f"blocks of {n}: {3 ** n:>3} codewords   {bits_per_symbol(n):.4f} bits per symbol   "
          f"gap {bits_per_symbol(n) - H:.4f}   bound 1/n = {1 / n:.4f}")

Q = {"A": 0.6, "B": 0.3, "C": 0.1}
cross = -sum(P[s] * np.log2(Q[s]) for s in P)
print(f"H(p, q) = {cross:.4f}")
for n in (1, 3, 6):
    print(f"code built on q, blocks of {n}: {bits_per_symbol(n, model=Q):.4f} bits per symbol of p")

rng = np.random.default_rng(1948)
message = "".join(rng.choice(list(P), size=30_000, p=list(P.values())))
_, code = block_code(P, 3)
sent = sum(len(code[message[i:i + 3]]) for i in range(0, len(message), 3))
print(f"30 000 symbols in blocks of 3: {sent} bits, {sent / len(message):.4f} per symbol")
blocks, code = block_code(P, 3)
prob = np.array([np.prod([P[c] for c in b]) for b in blocks])
length = np.array([len(code[b]) for b in blocks])
spread = np.sqrt((prob * (length - (prob * length).sum()) ** 2).sum())
print(f"standard error per symbol over 10 000 blocks: {spread / np.sqrt(10_000) / 3:.4f}")
print("pair code:", block_code(P, 2)[1])
