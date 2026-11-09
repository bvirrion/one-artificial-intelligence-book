"""Exercise 7: h = 1, 2, 4, 8 heads at d = 64, one pre-norm block. The parameter count does not move."""
import torch
from lab.data import load_sample
from lab.gpt import GPT, GPTConfig
from lab.trainer import train

tok, tokens = load_sample()
for h in (1, 2, 4, 8):
    torch.manual_seed(1)
    model = GPT(GPTConfig(tok.vocab_size, d=64, heads=h, layers=1, block_size=32))
    print(f"h = {h}, d_h = {64 // h}: {sum(p.numel() for p in model.parameters())} parameters")
    train(model, tokens, log_every=3000, block_size=32)
