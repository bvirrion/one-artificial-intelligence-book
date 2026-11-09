"""Exercise 4: the weight difference of s06 comes from the order of one sum, not from sharding."""
import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import global_batch
from lab.gpt import GPT, GPTConfig
from lab.trainer import split

BATCH, BLOCK = 8, 64
tok, tokens = load_sample()
train_data, _ = split(tokens)
cfg = GPTConfig(tok.vocab_size, d=64, heads=2, layers=4, block_size=BLOCK)


def train(steps, slices):
    """One process; each step adds the gradients of `slices` equal slices of the global batch."""
    torch.manual_seed(1)
    model = GPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(2)
    for _ in range(steps):
        x, y = global_batch(train_data, g, 1, BATCH, BLOCK, 0)
        opt.zero_grad()
        loss = 0.0
        for xs, ys in zip(x.chunk(slices), y.chunk(slices), strict=True):
            part = F.cross_entropy(model(xs).flatten(0, 1), ys.flatten()) / slices
            part.backward()
            loss += part.item()
        opt.step()
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()]), loss


print("largest weight difference from one process on the whole batch, no process but this one")
for steps in (1, 10, 20, 40, 60, 80, 100):
    (whole, loss), (two, loss2), (four, loss4) = train(steps, 1), train(steps, 2), train(steps, 4)
    print(f"after {steps:3} steps: two halves {(two - whole).abs().max():.2e}, "
          f"four quarters {(four - whole).abs().max():.2e}; last losses {loss:.4f} {loss2:.4f} {loss4:.4f}")
print(f"largest weight after 100 steps: {whole.abs().max():.4f}")
