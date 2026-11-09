import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.model import TinyGPT
from lab.trainer import split, windows

BATCH, BLOCK, WIDTH, SLICES = 32, 32, 32, (20, 4, 4, 4)  # one rank holds more windows
tok, tokens = load_sample()
train_data, _ = split(tokens)
torch.manual_seed(1)
model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
starts = torch.randint(len(train_data) - BLOCK - 1, (BATCH,), generator=torch.Generator().manual_seed(2))
x, y = windows(train_data, starts, BLOCK)


def gradient(x, y):
    """The gradient of the mean loss over the windows given, as one flat vector."""
    model.zero_grad()
    F.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
    return torch.cat([p.grad.flatten() for p in model.parameters()])


whole = gradient(x, y)
parts = [gradient(xs, ys) for xs, ys in zip(x.split(SLICES), y.split(SLICES), strict=True)]
plain = torch.stack(parts).mean(0)
print(f"{whole.numel():,} gradient entries; slices of {list(SLICES)} windows")
print(f"largest |whole|                  {whole.abs().max():.2e}")
print(f"largest |mean of means - whole|  {(plain - whole).abs().max():.2e}")
print(f"float32 spacing at |whole| max   {torch.finfo(torch.float32).eps * whole.abs().max():.2e}")
weighted = sum(n / BATCH * part for n, part in zip(SLICES, parts, strict=True))
for name, estimate in (("mean of means", plain), ("weighted by size", weighted)):
    print(f"{name:>16}: relative error {(estimate - whole).norm() / whole.norm():.2e}")
