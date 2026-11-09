import torch
from torch.nn import functional as F


def log_softmax(z):
    top = z.max(dim=-1, keepdim=True).values
    shifted = z - top
    return shifted - shifted.exp().sum(dim=-1, keepdim=True).log()


torch.manual_seed(0)
for scale in (1.0, 100.0, 1000.0, 10000.0):
    z = torch.randn(64, 10, dtype=torch.float32) * scale
    ours, theirs = log_softmax(z), F.log_softmax(z, dim=1)
    naive = torch.log(torch.softmax(z, dim=1))
    print(f"logits x {scale:7.0f}  ours against torch {(ours - theirs).abs().max().item():.1e}"
          f"  naive: -inf entries {naive.isinf().sum().item():3d} of 640")
