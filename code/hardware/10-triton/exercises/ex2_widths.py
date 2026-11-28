"""s04's softmax on rows of 1, 7, 1,000, 1,024 and 1,025 columns: the tile each needs and the
share of it the mask switches off, and the largest difference from torch."""
import common  # noqa: F401
import torch
import triton
from s04_softmax import softmax

for cols in (1, 7, 1000, 1024, 1025):
    x = torch.randn(8, cols, generator=torch.Generator().manual_seed(cols)) * 4
    block = triton.next_power_of_2(cols)
    diff = (softmax(x) - torch.softmax(x, 1)).abs().max().item()
    print(f"{cols:5d} columns: tile {block:5d}, {1 - cols / block:5.1%} masked,"
          f" max |difference| {diff:.1e}")
