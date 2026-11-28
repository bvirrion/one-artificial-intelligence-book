"""Arithmetic intensity of an (M x 1,024) by (1,024 x 1,024) product as M grows, at 4 bytes an
element and at 2, against the laptop's ridge and two published ones."""
import common  # noqa: F401
from lab.roofline import intensity
from laptop_roof import laptop_roof

K = N = 1024
RIDGES = {"laptop": laptop_roof().ridge(), "A100 FP32": 19.5e12 / 1555e9,
          "A100 FP16 tensor": 312e12 / 1555e9}
print("  ".join(f"{name} ridge {r:.1f}" for name, r in RIDGES.items()))
for M in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096):
    i4 = intensity(2 * M * K * N, 4 * (M * K + K * N + M * N))
    i2 = i4 * 2
    print(f"M = {M:5d}: {i4:7.2f} FLOP/byte at 4 bytes, {i2:7.2f} at 2 bytes")
for name, r in RIDGES.items():
    size = 2 if "FP16" in name else 4
    M = next(m for m in range(1, 100000)
             if intensity(2 * m * K * N, size * (m * K + K * N + m * N)) >= r)
    print(f"{name}: compute-bound from M = {M} at {size} bytes an element")
