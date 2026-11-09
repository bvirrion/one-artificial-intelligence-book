"""Exercise 3: the identity block of s04, with the eps correction left out, and on an input with negatives."""
import torch
from res_steps import load

names = load("s04_identity", "\ntorch.manual_seed(0)\nshallow")
Block, make_identity = names["Block"], names["make_identity"]
torch.manual_seed(0)
h = torch.relu(torch.randn(8, 16, 7, 7))
block = Block(16, 16)
make_identity(block)
block.eval()
with torch.no_grad():
    print(f"as built:            largest change {(block(h) - h).abs().max():.1e}")
    block.bn1.weight.fill_(1.0)
    block.bn2.weight.fill_(1.0)
    print(f"without the eps fix: largest change {(block(h) - h).abs().max():.1e}")
    make_identity(block)
    signed = torch.randn(8, 16, 7, 7)
    print(f"on signed input:     largest change {(block(signed) - signed).abs().max():.1e}")
