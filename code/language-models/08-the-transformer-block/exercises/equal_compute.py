"""Exercise 4: N = 1, 2, 4 at the same compute. Steps fall as N grows, so that steps times N is 3 000."""
import torch
from lab.data import load_sample
from lab.gpt import GPT, GPTConfig
from lab.trainer import train

tok, tokens = load_sample()
for layers, steps in ((1, 3000), (2, 1500), (4, 750)):
    torch.manual_seed(1)
    model = GPT(GPTConfig(tok.vocab_size, d=64, heads=2, layers=layers, block_size=32))
    print(f"N = {layers}, {steps} steps")
    train(model, tokens, steps=steps, log_every=steps, block_size=32)
