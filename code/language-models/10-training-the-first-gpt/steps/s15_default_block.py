import torch
from lab.data import load_sample
from lab.gpt import GPT, GPTConfig
from lab.trainer import train

tok, tokens = load_sample()
cfg = GPTConfig(tok.vocab_size, d=64, heads=2, layers=2, block_size=64)
for block_size in (32, cfg.block_size):
    torch.manual_seed(1)
    model = GPT(cfg)
    before = model.position.weight.detach().clone()
    train(model, tokens, steps=500, block_size=block_size, log_every=500)
    moved = (model.position.weight - before).abs().amax(dim=1)
    print(f"block_size={block_size}: rows 0-31 moved up to {moved[:32].max():.4f}, rows 32-63 {moved[32:].max():.4f}")
