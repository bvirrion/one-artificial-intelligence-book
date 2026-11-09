"""Exercise 5: how the spread of a random-window evaluation shrinks with the number of windows."""
import statistics

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.gpt import GPT, GPTConfig
from lab.trainer import split, train, windows


@torch.no_grad()
def random_windows_loss(model, data, seed, n):
    x, y = windows(data, torch.randint(len(data) - 33, (n,), generator=torch.Generator().manual_seed(seed)), 32)
    return F.cross_entropy(model(x).reshape(-1, model.cfg.vocab_size), y.reshape(-1)).item()


tok, tokens = load_sample()
torch.manual_seed(1)
model = GPT(GPTConfig(tok.vocab_size, d=64, heads=2, layers=2, block_size=32))
train(model, tokens, quiet=True)
_, val_data = split(tokens)
for n in (64, 256, 1024):
    draws = [random_windows_loss(model, val_data, seed, n) for seed in range(20)]
    print(f"n = {n:4d}: mean {statistics.mean(draws):.3f}, standard deviation {statistics.stdev(draws):.4f}, 20 draws")
