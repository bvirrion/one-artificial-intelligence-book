import math

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.gpt import GPT, GPTConfig
from lab.invariants import assert_first_loss
from lab.trainer import split, windows

tok, tokens = load_sample()
train_data, val_data = split(tokens)
g = torch.Generator().manual_seed(1)
x, y = windows(train_data, torch.randint(len(train_data) - 33, (4,), generator=g), block_size=32)
torch.manual_seed(1)
model = GPT(GPTConfig(tok.vocab_size, d=64, heads=2, layers=2, block_size=32))
logits = model(x)
print(f"logits {tuple(logits.shape)}, targets {tuple(y.shape)}")
loss = F.cross_entropy(logits.reshape(-1, tok.vocab_size), y.reshape(-1))
print(f"untrained loss {loss.item():.4f}, ln {tok.vocab_size} = {math.log(tok.vocab_size):.4f}")
assert_first_loss(model, tok.vocab_size)
torch.nn.init.normal_(model.head.weight, std=1.0)
print(f"with head weights of size 1: {F.cross_entropy(model(x).reshape(-1, tok.vocab_size), y.reshape(-1)):.4f}")
assert_first_loss(model, tok.vocab_size)
