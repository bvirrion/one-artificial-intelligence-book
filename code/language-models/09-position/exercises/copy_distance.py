"""Exercise 5: the copy task at distances k = 1, 4, 16 and 28, learned positions against RoPE.

Both solve every distance within 1000 steps, so we print how many steps each takes to bring the loss below 0.1."""
import torch
from lab.gpt import GPT, GPTConfig
from positions import Rope, copy_loss


def steps_to_solve(model, k, most=1000, every=5):
    g, test = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1234)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(most + 1):
        if step % every == 0:
            with torch.no_grad():
                if copy_loss(model, test.manual_seed(1234), k=k, batch_size=256).item() < 0.1:
                    return step
        loss = copy_loss(model, g, k=k)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return None


cfg = GPTConfig(16, d=64, heads=2, layers=1, block_size=32)
for k in (1, 4, 16, 28):
    row = []
    for kind in (GPT, Rope):
        torch.manual_seed(1)
        row.append(steps_to_solve(kind(cfg), k))
    print(f"k = {k:2d}: learned {row[0]} steps, rope {row[1]} steps, {32 - k} targets per window")
