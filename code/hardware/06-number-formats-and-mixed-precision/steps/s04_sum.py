"""Add 1 to a running total 10,000 times, keeping the total in bfloat16, in float16 and in
float32: a narrow total stops growing once 1 is less than half the gap between its numbers."""
import torch

for dtype in (torch.bfloat16, torch.float16, torch.float32):
    total, one = torch.zeros((), dtype=dtype), torch.ones((), dtype=dtype)
    for _ in range(10_000):
        total = total + one  # rounded to the total's format after every addition
    print(f"{str(dtype):15s} total {total.item():8.0f}")
