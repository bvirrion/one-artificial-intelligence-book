"""Closed forms of the two counts, for T a multiple of square tiles of side b, one head of size
d, float32: the kernel reads Q and writes O once, and reads K and V for n(n + 1)/2 tile pairs,
n = T / b; lab.gpt's lines move 32 bytes an element of the T x T scores, plus the mask, plus
16 bytes an element of Q, K, V and O. Checked against s06's model and s07's dispatch count."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s06_count import kernel_bytes  # noqa: E402
from s07_default_traffic import Traffic, gpt_lines  # noqa: E402

torch.set_num_threads(1)
heads, d, b = 4, 32, 32
for T in (128, 512, 2048):
    n = T // b
    kernel = heads * 4 * d * T * (n + 3)                   # 4d(2T + 2 b n(n + 1)/2)
    default = heads * (32 * T * T + 16 * T * d) + T * T    # the mask is read once, 1 byte
    q, k, v = torch.randn(3, heads, T, d).unbind(0)
    with Traffic() as count:
        gpt_lines(q, k, v)
    print(f"T {T:4d}: kernel {kernel:12,d} (model {kernel_bytes(T, d, b, b, heads):12,d}),"
          f" lab.gpt {default:13,d} (counted {count.bytes:13,d}), ratio {default / kernel:5.2f}")
print(f"limit of the ratio as T grows: 32 b / (4 d) = {32 * b / (4 * d):.2f}")
