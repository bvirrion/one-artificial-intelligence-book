"""Exercise 5: the width of the feed-forward layer, m = 1, 2, 4, 8, in one pre-norm block with 2 heads."""
import torch
from lab.data import load_sample
from lab.gpt import GPT, GPTConfig
from lab.trainer import train

tok, tokens = load_sample()
for m in (1, 2, 4, 8):
    torch.manual_seed(1)
    model = GPT(GPTConfig(tok.vocab_size, d=64, heads=2, layers=1, block_size=32, ff_mult=m))
    print(f"m = {m}: {sum(p.numel() for p in model.parameters())} parameters")
    train(model, tokens, log_every=3000, block_size=32)
