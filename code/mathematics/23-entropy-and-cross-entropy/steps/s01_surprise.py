"""Surprise: the log, base 2, of one over a probability."""
import math

for name, p in (("a fair coin lands heads", 0.5), ("the sun rises", 1.0), ("a fair die shows six", 1 / 6),
                ("one ticket in a million wins", 1e-6)):
    print(f"{name:>30}: p = {p:.6f}   surprise {math.log2(1 / p):6.3f} bits")
print(f"two fair coins both heads: {math.log2(1 / 0.25):.3f} bits, which is 1 + 1")
