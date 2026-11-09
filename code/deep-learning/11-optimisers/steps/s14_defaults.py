import torch
from torch import nn

layer = nn.Linear(4, 4)
for name in ("SGD", "Adam", "AdamW"):
    opt = getattr(torch.optim, name)(layer.parameters(), lr=0.001)
    print(f"{name:5s} default weight_decay {opt.defaults['weight_decay']}")
