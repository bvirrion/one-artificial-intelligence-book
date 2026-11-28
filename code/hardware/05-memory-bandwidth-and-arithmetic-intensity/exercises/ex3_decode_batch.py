"""The decode batch at which one 4,096 x 16,384 weight matrix turns compute-bound, on four
roofs: weights at 4 bytes on the laptop and the A100's FP32 lanes, 2 on the matrix units."""
import common  # noqa: F401
from lab.roofline import Roof
from laptop_roof import laptop_roof

d, ff = 4096, 16384
ROOFS = [(laptop_roof(), 4), (Roof(19.5e12, 1555e9, "A100, FP32"), 4),
         (Roof(312e12, 1555e9, "A100, FP16 tensor"), 2),
         (Roof(275e12, 1200e9, "TPU v4, bf16"), 2)]
for roof, size in ROOFS:
    B = next(b for b in range(1, 10**5)
             if roof.limit(2 * b * d * ff, size * (d * ff + b * d + b * ff)) == "compute")
    print(f"{roof.name:18s} ridge {roof.ridge():7.2f}: compute-bound from batch {B}")
