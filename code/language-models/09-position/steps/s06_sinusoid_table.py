import math

import torch


def sinusoids(T, d):
    """PE(p, 2i) = sin(p / 10000^(2i/d)) and PE(p, 2i + 1) = cos(p / 10000^(2i/d))."""
    angle = torch.arange(T)[:, None] / 10000 ** (torch.arange(0, d, 2) / d)
    table = torch.zeros(T, d)
    table[:, 0::2], table[:, 1::2] = angle.sin(), angle.cos()
    return table


table = sinusoids(32, 8)
for p in (0, 1, 2, 16, 31):
    print(f"p = {p:2d}:", " ".join(f"{v:6.3f}" for v in table[p].tolist()))
print("wavelengths:", [round(2 * math.pi * 10000 ** (2 * i / 8), 1) for i in range(4)])
near, far = (table[5] - table[6]).norm(), (table[5] - table[25]).norm()
print(f"distance from p = 5 to p = 6: {near:.3f}, to p = 25: {far:.3f}")
