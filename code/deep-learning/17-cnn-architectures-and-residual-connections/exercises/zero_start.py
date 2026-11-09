"""Exercise 5: the last batch norm of every residual block started at zero: identity at the start, then trained."""
import torch
from res_steps import load

names = load("s09_start", "\nfor plain in (True, False):")
Block, net, relative_change = names["Block"], names["net"], names["relative_change"]
train, scores = load("s07_residual")["train"], load("s07_residual")["scores"]
for zero in (False, True):
    torch.manual_seed(0)
    model = net(7)
    if zero:
        for block in model:
            if isinstance(block, Block):
                torch.nn.init.zeros_(block.bn2.weight)
    start = relative_change(model)
    train(model)
    print(f"{'zero' if zero else 'one '} start: change at the start {min(start):.2f} to {max(start):.2f};"
          f"  44 layers trained, training loss {scores(model)[0]:.3f}")
