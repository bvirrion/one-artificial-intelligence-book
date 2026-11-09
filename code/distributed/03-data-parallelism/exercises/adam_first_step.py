"""Exercise 7: how Adam's first step turns a rounding difference in a gradient into a difference in the weights."""
import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.model import TinyGPT
from lab.trainer import split, windows

BATCH, BLOCK, WIDTH, LR, EPS = 32, 32, 32, 3e-3, 1e-8
tok, tokens = load_sample()
train_data, _ = split(tokens)
torch.manual_seed(1)
model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
starts = torch.randint(len(train_data) - BLOCK - 1, (BATCH,), generator=torch.Generator().manual_seed(2))
x, y = windows(train_data, starts, BLOCK)


def gradient(x, y):
    model.zero_grad()
    F.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
    return torch.cat([p.grad.flatten() for p in model.parameters()])


whole = gradient(x, y)
four = torch.stack([gradient(xs, ys) for xs, ys in zip(x.chunk(4), y.chunk(4), strict=True)]).mean(0)


def first_update(g):
    """Adam's first update after bias correction: lr * g / (|g| + eps)."""
    return LR * g / (g.abs() + EPS)


dg, du = (four - whole).abs(), (first_update(four) - first_update(whole)).abs()
i = du.argmax()
print(f"largest gradient difference {dg.max():.2e}; largest update difference {du.max():.2e}")
print(f"at that entry: gradient {whole[i]:.2e}, gradient difference {dg[i]:.2e}")
print(f"lr * eps * difference / (|g| + eps)^2 = {LR * EPS * dg[i] / (whole[i].abs() + EPS) ** 2:.2e}")
print(f"entries with |gradient| below 1e-6: {(whole.abs() < 1e-6).sum().item():,} of {whole.numel():,}")
