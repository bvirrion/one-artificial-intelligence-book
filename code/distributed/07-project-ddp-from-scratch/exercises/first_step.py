"""Exercise 8: the weight that moves most differently in the first step, and why: Adam near a zero gradient."""
import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import global_batch
from lab.model import TinyGPT
from lab.trainer import split

LR, EPS = 3e-3, 1e-8
tok, tokens = load_sample()
train_data, _ = split(tokens)
torch.manual_seed(1)
model = TinyGPT(tok.vocab_size, d=32, block_size=32)


def gradient(x, y):
    model.zero_grad()
    F.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
    return torch.cat([p.grad.flatten() for p in model.parameters()])


slices = [gradient(*global_batch(train_data, torch.Generator().manual_seed(2), 4, 8, 32, r)) for r in range(4)]
four = (((slices[0] + slices[1]) + slices[2]) + slices[3]) / 4  # as rank 0 adds them, in rank order
one = gradient(*global_batch(train_data, torch.Generator().manual_seed(2), 1, 32, 32, 0))


def adam_first_update(g):
    """AdamW's first step with bias correction, before weight decay: lr * g / (|g| + eps)."""
    return LR * g / (g.abs() + EPS)


gap = (adam_first_update(four) - adam_first_update(one)).abs()
i = gap.argmax().item()
print(f"largest first-step difference {gap[i].item():.1e} at weight {i:,}")
print(f"  its gradient: one process {one[i].item():.3e}, four ranks {four[i].item():.3e}")
up_one, up_four = adam_first_update(one)[i].item(), adam_first_update(four)[i].item()
print(f"  its update:   one process {up_one:.3e}, four ranks {up_four:.3e}")
print(f"weights whose gradient is below 1e-7 in size: {(one.abs() < 1e-7).sum().item():,} of {one.numel():,}")
print(f"largest gradient difference anywhere: {(four - one).abs().max().item():.1e}")
