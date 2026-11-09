"""Exercise 8: the gap of the last section, with half the training text."""
import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.gpt import GPT, GPTConfig
from lab.trainer import evaluate, split, windows

tok, tokens = load_sample()
train_data, val_data = split(tokens)
half = train_data[: len(train_data) // 2]
torch.manual_seed(1)
model = GPT(GPTConfig(tok.vocab_size, d=64, heads=2, layers=2, block_size=32))
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
g = torch.Generator().manual_seed(1)
for step in range(6001):
    x, y = windows(half, torch.randint(len(half) - 33, (32,), generator=g), 32)
    loss = F.cross_entropy(model(x).reshape(-1, tok.vocab_size), y.reshape(-1))
    if step % 1000 == 0:
        seen, every = evaluate(model, half, 32)[0], evaluate(model, val_data, 32)[0]
        print(f"step {step:5d}  epochs {step * 32 * 32 / len(half):5.1f}  train windows {seen:5.2f}  val {every:5.2f}")
    opt.zero_grad()
    loss.backward()
    opt.step()
