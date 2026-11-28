"""The array multiplier at 4 and 8 bits, checked on every pair of inputs at once against
Python's product, with its gates counted by kind."""
from collections import Counter

from arraymult import evaluate, multiplier

for n in (4, 8):
    net, product, _ = multiplier(n)
    pairs = 1 << (2 * n)  # pair k: a = k mod 2^n, b = k div 2^n
    mask = (1 << pairs) - 1
    bit = [sum(1 << k for k in range(pairs) if (k >> i) & 1) for i in range(2 * n)]
    bits = evaluate(net, product, bit[:n], bit[n:], mask)
    got = [sum(((bits[w] >> k) & 1) << w for w in range(2 * n)) for k in range(pairs)]
    right = sum(g == (k % (1 << n)) * (k >> n) for k, g in enumerate(got))
    kinds = Counter(kind for kind, *_ in net.gates)
    counts = ", ".join(f"{k} {v}" for k, v in sorted(kinds.items()))
    print(f"{n} x {n} bits: {len(net.gates)} gates ({counts}); {right:,} of {pairs:,} right")
