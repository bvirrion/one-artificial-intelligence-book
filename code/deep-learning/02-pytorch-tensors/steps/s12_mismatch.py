import torch
from torch import nn

model = nn.Linear(4, 2).to("meta")
x = torch.zeros(1, 4)
model(x)
