import torch

x = torch.tensor([-0.5, 0.1234, 0.9])
bits = 8


def show(values):
    return "[" + ", ".join(f"{v:.4f}" for v in values.tolist()) + "]"


qmax = 2 ** (bits - 1) - 1                      # symmetric: integers -127..127, and 0 is 0
scale = x.abs().max() / qmax
q = torch.round(x / scale)
print(f"symmetric:  scale {scale:.6f}, q {q.int().tolist()}, back {show(scale * q)}")

levels = 2**bits - 1                            # asymmetric: integers 0..255 spread over [min, max]
scale = (x.max() - x.min()) / levels
zero = torch.round(-x.min() / scale)
q = torch.round(x / scale) + zero
print(f"asymmetric: scale {scale:.6f}, zero {int(zero)}, q {q.int().tolist()}, back {show(scale * (q - zero))}")
