import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.gpt import GPT, GPTConfig
from lab.invariants import assert_overfits_batch
from lab.trainer import split, windows

tok, tokens = load_sample()
cfg = GPTConfig(tok.vocab_size, d=64, heads=2, layers=2, block_size=32)
train_data, _ = split(tokens)
x, y = windows(train_data, torch.randint(len(train_data) - 33, (32,), generator=torch.Generator().manual_seed(1)), 32)
torch.manual_seed(1)
model = GPT(cfg)
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
for step in range(301):
    loss = F.cross_entropy(model(x).reshape(-1, tok.vocab_size), y.reshape(-1))
    if step % 100 == 0:
        print(f"step {step:3d}  loss on one batch {loss.item():.3f}")
    opt.zero_grad()
    loss.backward()
    opt.step()
torch.manual_seed(1)
assert_overfits_batch(GPT(cfg), x, y)
print("assert_overfits_batch: passes")
