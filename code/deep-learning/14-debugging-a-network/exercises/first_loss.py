"""The first loss of the chapter's network over five seeds, and with the output layer set to zero."""
import math

import torch
from lab.images import load_fashion
from torch import nn
from torch.nn import functional as F

train_x, train_y, _, _ = load_fashion()
x, y = train_x[:64].flatten(1), train_y[:64]
for seed in range(5):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10))
    with torch.no_grad():
        logits = model(x)
    zeroed = F.cross_entropy(logits * 0, y).item()
    print(f"seed {seed}: first loss {F.cross_entropy(logits, y).item():.3f}   logit spread {logits.std():.3f}"
          f"   output layer zeroed {zeroed:.4f}")
print(f"ln 10 = {math.log(10):.4f}   ln 1000 = {math.log(1000):.4f}")
