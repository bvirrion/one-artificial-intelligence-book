import torch
from lab.gpt import GPTConfig
from lab.modern import GroupedAttention

cfg = GPTConfig(528, 64, 8, 2, 64)
try:
    GroupedAttention(cfg, groups=3)
except ValueError as error:
    print(f"ValueError: {error}")

# without the check: 8 // 3 = 2 copies of 3 key heads make 6 heads, against 8 query heads
q = torch.zeros(1, 8, 5, 8)
k = torch.zeros(1, 3, 5, 8).repeat_interleave(8 // 3, dim=1)
try:
    q @ k.transpose(-2, -1)
except RuntimeError as error:
    print(f"RuntimeError: {str(error).splitlines()[0]}")
