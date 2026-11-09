"""Exercise 4: what the overfit test catches, and what it doesn't."""
import torch
from lab.data import load_sample
from lab.gpt import GPT, GPTConfig
from lab.invariants import assert_overfits_batch
from lab.trainer import split, windows

tok, tokens = load_sample()
cfg = GPTConfig(tok.vocab_size, d=64, heads=2, layers=2, block_size=32)
train_data, _ = split(tokens)
starts = torch.randint(len(train_data) - 33, (32,), generator=torch.Generator().manual_seed(1))
x, y = windows(train_data, starts, 32)
cases = {"the lab's setting": (y, 3e-3), "a rate of 1e-5": (y, 1e-5), "targets not shifted": (x, 3e-3),
         "targets shuffled across the batch": (y[torch.randperm(32, generator=torch.Generator().manual_seed(0))], 3e-3)}
for name, (target, lr) in cases.items():
    torch.manual_seed(1)
    try:
        assert_overfits_batch(GPT(cfg), x, target, lr=lr)
        print(f"{name}: passes")
    except AssertionError as error:
        print(f"{name}: fails, {error}")
