import math
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from coder import Encoder, quantise  # noqa: E402

message = "abracadabra"
alphabet = sorted(set(message))
cum = quantise([message.count(s) / len(message) for s in alphabet])
print("symbol  counts of 65,536  share")
for i, s in enumerate(alphabet):
    print(f"  {s}     {cum[i + 1] - cum[i]:16,d}  {(cum[i + 1] - cum[i]) / cum[-1]:.4f}")

low, width = Fraction(0), Fraction(1)
for s in message[:4]:
    i = alphabet.index(s)
    low += width * Fraction(int(cum[i]), int(cum[-1]))
    width *= Fraction(int(cum[i + 1] - cum[i]), int(cum[-1]))
    print(f"after {s!r}: [{float(low):.6f}, {float(low + width):.6f}),"
          f" width {float(width):.6f}")

enc = Encoder()
for s in message:
    enc.encode(cum, alphabet.index(s))
bits = enc.finish()
bound = -sum(math.log2((cum[alphabet.index(s) + 1] - cum[alphabet.index(s)]) / cum[-1])
             for s in message)
print(f"{len(message)} symbols -> {len(bits)} bits: {''.join(map(str, bits))}")
print(f"bound, minus log2 of the message's probability: {bound:.2f} bits")
