"""The 32 bits of four float32 values, split by hand into sign, exponent and significand, and
each value rebuilt from its three fields. struct gives the bits."""
import struct


def fields(x):
    (bits,) = struct.unpack(">I", struct.pack(">f", x))  # the float32 nearest to x, as an int
    return bits >> 31, (bits >> 23) & 0xFF, bits & 0x7FFFFF


for x in (0.1, 1.0, 65504.0, 1e-8):
    sign, exponent, fraction = fields(x)
    value = (-1) ** sign * (1 + fraction / 2**23) * 2.0 ** (exponent - 127)
    print(f"{x!r:>7}: sign {sign}, exponent {exponent:08b} = 2^{exponent - 127:+d}, "
          f"significand 1.{fraction:023b}")
    stored = struct.unpack(">f", struct.pack(">f", x))[0]
    print(f"{'':9}rebuilt {value!r}, struct's float32 {stored!r}")
