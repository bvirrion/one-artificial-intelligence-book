"""Exercise 7: cross-attention under shuffled queries, and under shuffled key-value pairs."""
import torch
from lab.attention import scaled_dot_product

torch.manual_seed(0)
q, k, v = torch.randn(3, 8), torch.randn(5, 8), torch.randn(5, 8)
out, _ = scaled_dot_product(q, k, v)
qp, kp = torch.tensor([2, 0, 1]), torch.tensor([4, 1, 3, 0, 2])
gaps = {
    "queries shuffled, against the outputs shuffled": scaled_dot_product(q[qp], k, v)[0] - out[qp],
    "key-value pairs shuffled together, against the outputs": scaled_dot_product(q, k[kp], v[kp])[0] - out,
    "keys shuffled alone, against the outputs": scaled_dot_product(q, k[kp], v)[0] - out,
}
for name, gap in gaps.items():
    print(f"{name}: {gap.abs().max():.1e}")
