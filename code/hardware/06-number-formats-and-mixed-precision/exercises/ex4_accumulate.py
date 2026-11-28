"""10,000 ones in bfloat16, summed four ways: a bfloat16 running total, a float32 running total
of the same bfloat16 inputs, Kahan's compensated sum kept in bfloat16, and torch.sum."""
import torch

ones = torch.ones(10_000, dtype=torch.bfloat16)
total = torch.zeros((), dtype=torch.bfloat16)
wide = torch.zeros((), dtype=torch.float32)
kahan, carry = torch.zeros((), dtype=torch.bfloat16), torch.zeros((), dtype=torch.bfloat16)
for x in ones:
    total = total + x
    wide = wide + x.float()  # the inputs stay bfloat16; only the total is wider
    y = x - carry  # Kahan: carry the part of each addition the total could not hold
    t = kahan + y
    carry = (t - kahan) - y
    kahan = t
print(f"bfloat16 total {total.item():g}; float32 total {wide.item():g}; "
      f"Kahan in bfloat16 {kahan.item():g}")
print(f"torch.sum on bfloat16: {ones.sum().item():g} (float32 inside, rounded to bfloat16 once)")
