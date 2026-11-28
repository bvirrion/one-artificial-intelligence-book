"""Six 16-bit patterns read as float16, decoded by hand and by numpy, and one read as bfloat16."""
import ml_dtypes
import numpy as np


def decode_half(bits):
    sign, exponent, fraction = bits >> 15, (bits >> 10) & 0x1F, bits & 0x3FF
    if exponent == 0x1F:
        return "nan" if fraction else ("-inf" if sign else "inf")
    if exponent == 0:  # subnormal: no hidden 1, the exponent of the smallest normal
        return repr((-1) ** sign * fraction / 2**10 * 2.0**-14)
    return repr((-1) ** sign * (1 + fraction / 2**10) * 2.0 ** (exponent - 15))


for bits in (0x3C00, 0xC000, 0x7BFF, 0x0400, 0x0001, 0x7C00, 0x7E00):
    numpy_value = np.array([bits], dtype=np.uint16).view(np.float16)[0]
    print(f"float16 {bits:016b}: by hand {decode_half(bits):>22s}, numpy {float(numpy_value)!r}")
value = np.array([0x3F80], dtype=np.uint16).view(ml_dtypes.bfloat16)[0]
print(f"bfloat16 {0x3F80:016b}: {float(value)!r}, the top half of float32 1.0 (0x3F800000)")
