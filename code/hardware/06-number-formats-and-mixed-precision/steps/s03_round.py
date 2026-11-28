"""Round float32 to bfloat16 by hand: keep the top 16 bits, round to nearest, ties to even.
Compared bit for bit with torch's cast on a million values; then truncation, the mutant."""
import numpy as np
import torch

rng = np.random.default_rng(0)
x = (rng.standard_normal(10**6) * 10.0 ** rng.integers(-30, 30, 10**6)).astype(np.float32)
bits = x.view(np.uint32)


def round_nearest_even(bits):
    lowest_kept = (bits >> 16) & 1  # the last bit bfloat16 keeps
    return ((bits + 0x7FFF + lowest_kept) >> 16).astype(np.uint16)  # a tie rounds to even


def truncate(bits):
    return (bits >> 16).astype(np.uint16)


torch_bits = torch.from_numpy(x).bfloat16().view(torch.int16).numpy().view(np.uint16)
for name, rounder in (("nearest even", round_nearest_even), ("truncation", truncate)):
    print(f"{name:12s} differs from torch's cast on {(rounder(bits) != torch_bits).sum():,} "
          f"of {x.size:,} values")
ties = np.array([0x3F808000, 0x3F818000], dtype=np.uint32)  # 1 + 2^-8, 1 + 3 * 2^-8: halfway
up = (round_nearest_even(ties).astype(np.uint32) << 16).view(np.float32)
print(f"ties: {ties.view(np.float32)} round to {up}")
