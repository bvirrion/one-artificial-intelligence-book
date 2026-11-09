import torch
from lab.data import load_sample
from lab.trainer import split, windows

tok, tokens = load_sample()
train_data, val_data = split(tokens)
g = torch.Generator().manual_seed(1)
starts = torch.randint(len(train_data) - 32 - 1, (4,), generator=g)
x, y = windows(train_data, starts, block_size=32)
print(" t  x[t]           y[t]")
for t in range(8):
    print(f"{t:2d}  {ascii(tok.decode([x[0, t].item()])):14} {ascii(tok.decode([y[0, t].item()]))}")
print(f"x[1:] equals y[:-1]: {torch.equal(x[:, 1:], y[:, :-1])}")
