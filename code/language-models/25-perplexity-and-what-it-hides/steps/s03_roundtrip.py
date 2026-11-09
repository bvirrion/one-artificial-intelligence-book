import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from coder import Decoder, Encoder, from_bytes, quantise, to_bytes  # noqa: E402

rng = np.random.default_rng(0)
p = rng.dirichlet(np.full(20, 0.3))
cum = quantise(p)
share = np.diff(cum) / cum[-1]
print(f"20 symbols, shares from {share.min():.6f} to {share.max():.3f}")
print("     length    bytes     bits  bound bits  extra bits  decoded right")
for n in (10, 100, 1000, 10000, 100000):
    message = rng.choice(20, size=n, p=share).tolist()
    enc = Encoder()
    for s in message:
        enc.encode(cum, s)
    bits = enc.finish()
    data = to_bytes(bits)
    dec = Decoder(from_bytes(data))
    same = [dec.decode(cum) for _ in message] == message
    bound = -sum(math.log2(share[s]) for s in message)
    print(f"{n:11,d} {len(data):8,d} {len(bits):8d} {bound:11.1f} {len(bits) - bound:11.2f}"
          f"  {same}")

rare = int(np.argmin(share))
message = [rare] * 2000
enc = Encoder()
for s in message:
    enc.encode(cum, s)
dec = Decoder(enc.finish())
same = [dec.decode(cum) for _ in message] == message
print(f"the rarest symbol 2,000 times: {len(enc.bits)} bits, decoded right {same}")
