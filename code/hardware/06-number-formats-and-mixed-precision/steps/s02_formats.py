"""The limits of three formats from their bit layouts alone: e exponent bits, m fraction bits.
Checked against torch.finfo and ml_dtypes.finfo."""
import ml_dtypes
import torch

FORMATS = {"float32": (8, 23, torch.float32, "float32"),
           "float16": (5, 10, torch.float16, "float16"),
           "bfloat16": (8, 7, torch.bfloat16, ml_dtypes.bfloat16)}
for name, (e, m, dtype, np_type) in FORMATS.items():
    bias = 2 ** (e - 1) - 1
    largest = (2 - 2.0**-m) * 2.0**bias  # all-ones fraction, largest finite exponent
    normal = 2.0 ** (1 - bias)  # smallest normal: exponent field 1, fraction 0
    subnormal = 2.0 ** (1 - bias - m)  # exponent field 0, only the last fraction bit set
    epsilon = 2.0**-m  # gap between 1 and the next number
    t, n = torch.finfo(dtype), ml_dtypes.finfo(np_type)
    assert (largest, normal, epsilon) == (t.max, t.smallest_normal, t.eps)
    assert subnormal == float(n.smallest_subnormal) and largest == float(n.max)
    print(f"{name:8s} bias {bias:3d}  max {largest:<11.6g} least normal {normal:<9.3g} "
          f"least subnormal {subnormal:<9.3g} eps {epsilon:.3g}")
