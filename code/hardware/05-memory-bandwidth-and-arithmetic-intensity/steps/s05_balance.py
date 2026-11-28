"""Machine balance: the peak FLOP/s over the bandwidth, for this laptop's core (measured in s02
and s04) and for two accelerators (published figures, chapters 3 and 4)."""
from lab.roofline import Roof
from laptop_roof import laptop_roof

ROOFS = [
    laptop_roof(),
    Roof(19.5e12, 1555e9, "A100, FP32"),  # whitepaper and data sheet
    Roof(312e12, 1555e9, "A100, FP16 tensor"),  # dense, no sparsity
    Roof(275e12, 1200e9, "TPU v4, bf16"),  # Google Cloud's TPU v4 page
]
for roof in ROOFS:
    print(roof)
