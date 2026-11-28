"""s05's counter on BASE's training step at sequence lengths 32 to 128: the matrix
products' FLOPs, the share of attention's two products, against lab.accounting."""
import common  # noqa: F401
import torch
import torch.nn.functional as F
from lab.base_model import BASE
from lab.gpt import GPT
from s05_flop_counter import CountFlops

torch.manual_seed(0)
model = GPT(BASE)
d, ff, h, N, v = BASE.d, BASE.ff_mult * BASE.d, BASE.heads, BASE.layers, BASE.vocab_size
for T in (32, 64, 128):
    ids = torch.randint(0, v, (2, T + 1))
    with CountFlops() as count:
        F.cross_entropy(model(ids[:, :-1]).flatten(0, 1), ids[:, 1:].flatten()).backward()
    model.zero_grad()
    per_seq = N * (8 * T * d * d + 4 * h * T * T * BASE.head_d + 4 * T * d * ff) + 2 * T * d * v
    total = sum(count.flops.values())
    print(f"T {T:3d}: {total:,} FLOPs, lab.accounting {3 * 2 * per_seq:,}; "
          f"bmm (attention) {100 * count.flops['bmm'] / total:4.1f} %")
