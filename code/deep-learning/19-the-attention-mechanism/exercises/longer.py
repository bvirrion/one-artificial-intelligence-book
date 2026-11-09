"""Exercise 5: trained on length 16, tested on lengths 8 to 32."""
import torch
from attn_steps import load

names = load("s04_weights", "\nwhole, symbols, model")
_, _, model = names["run"](16)
g = torch.Generator().manual_seed(5)
with torch.no_grad():
    for length in (8, 12, 16, 20, 24, 32):
        source, target = names["reversal_batch"](length, 1000, g)
        guess = model(source).argmax(2)
        right = (guess == target).float()
        first = right[:, : length // 2].mean().item()
        print(f"length {length:2d}: sequences {right.min(1).values.mean():.3f}, symbols {right.mean():.3f},"
              f" first half of the output {first:.3f}")
