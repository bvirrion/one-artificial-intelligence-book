"""Exercise 6: a learning-rate range test. Raise the rate by a constant factor at each step and watch the loss."""
import math

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.gpt import GPT, GPTConfig
from lab.trainer import split, windows

tok, tokens = load_sample()
train_data, _ = split(tokens)
torch.manual_seed(1)
model = GPT(GPTConfig(tok.vocab_size, d=64, heads=2, layers=2, block_size=32))
low, high, steps = 1e-5, 1.0, 300
opt = torch.optim.AdamW(model.parameters(), lr=low)
g = torch.Generator().manual_seed(1)
for step in range(steps):
    lr = low * (high / low) ** (step / (steps - 1))
    for group in opt.param_groups:
        group["lr"] = lr
    x, y = windows(train_data, torch.randint(len(train_data) - 33, (32,), generator=g), 32)
    loss = F.cross_entropy(model(x).reshape(-1, tok.vocab_size), y.reshape(-1))
    if step % 25 == 0 or not math.isfinite(loss.item()):
        print(f"step {step:3d}  rate {lr:.1e}  loss {loss.item():.2f}")
    if not math.isfinite(loss.item()):
        break
    opt.zero_grad()
    loss.backward()
    opt.step()
