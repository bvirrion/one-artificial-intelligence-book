import torch
from lab.data import load_sample
from lab.trainer import split, windows

tok, tokens = load_sample()
train_data, val_data = split(tokens)
print(f"{len(tokens)} tokens: {len(train_data)} to train on, {len(val_data)} to validate")
g = torch.Generator().manual_seed(1)
starts = torch.randint(len(train_data) - 32 - 1, (4,), generator=g)
x, y = windows(train_data, starts, block_size=32)
print(f"a batch: x {tuple(x.shape)}, y {tuple(y.shape)}, starting at {starts.tolist()}")
print(ascii(tok.decode(x[0].tolist())))
