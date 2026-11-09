"""Exercise 4: four backward passes on micro-batches of 8 windows, added up in p.grad, against one pass on all 32."""
import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.model import TinyGPT
from lab.trainer import split, windows

BATCH, BLOCK, WIDTH, MICRO = 32, 32, 32, 4
tok, tokens = load_sample()
train_data, _ = split(tokens)
torch.manual_seed(1)
model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
starts = torch.randint(len(train_data) - BLOCK - 1, (BATCH,), generator=torch.Generator().manual_seed(2))
x, y = windows(train_data, starts, BLOCK)


def flat_grad():
    return torch.cat([p.grad.flatten() for p in model.parameters()])


model.zero_grad()
F.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
whole = flat_grad()
for scale in (1, MICRO):
    model.zero_grad()
    for xs, ys in zip(x.chunk(MICRO), y.chunk(MICRO), strict=True):
        (F.cross_entropy(model(xs).flatten(0, 1), ys.flatten()) / scale).backward()  # p.grad adds up
    added = flat_grad()
    ratio = (added.norm() / whole.norm()).item()
    print(f"loss divided by {scale}: |added| / |whole| = {ratio:.4f}, largest |added - whole| = "
          f"{(added - whole).abs().max():.2e}")
