"""Exercise 8: a RoPE model trained on 32 tokens, read on 64, with its angles as they are or halved."""
import torch
from lab.data import load_sample
from lab.gpt import GPTConfig
from lab.trainer import train
from positions import Rope, loss_by_position

tok, tokens = load_sample()
torch.manual_seed(1)
model = Rope(GPTConfig(tok.vocab_size, d=64, heads=2, layers=1, block_size=64))
train(model, tokens, block_size=32, quiet=True)
print("positions     " + " ".join(f"{f'{p}-{p + 7}':>5}" for p in range(0, 64, 8)))
for name, scale in (("as trained", 1.0), ("halved", 0.5)):
    for block in model.blocks:
        block.attention.angles *= scale
    loss = loss_by_position(model, tokens)
    print(f"{name:13} " + " ".join(f"{v:5.2f}" for v in loss.view(8, 8).mean(1).tolist()))
