import torch
from lab.data import load_sample
from lab.gpt import GPT, GPTConfig
from lab.trainer import train

tok, tokens = load_sample()
cfg = GPTConfig(tok.vocab_size, d=64, heads=2, layers=2, block_size=32)
print("rate    val at step:" + "".join(f"{s:6d}" for s in range(0, 1001, 100)))
for lr in (3e-1, 3e-2, 3e-3, 3e-4):
    torch.manual_seed(1)
    history = train(GPT(cfg), tokens, steps=1000, lr=lr, record_every=100, quiet=True)
    print(f"{lr:.0e}" + " " * 13 + "".join(f"{v:6.2f}" for v in history.val))
