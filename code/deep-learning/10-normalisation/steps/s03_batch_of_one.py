import torch
from torch import nn

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Linear(8, 2))
x = torch.randn(2, 4)
print("a batch of 2 in training mode:", model(x).shape)
model.eval()
print("a batch of 1 in eval mode:", model(x[:1]).shape)
model.train()
print("a batch of 1 in training mode:")
model(x[:1])
